from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cyc.gkan import GKAN, make_graph
from epf import core
from epf.core import E, EPF, F64
from epf.optim import FusedLBFGS


class GKANEPF(EPF):
    def __init__(self, mesh_path, neurons=32, mpnn=2, degree=3, net_dtype="float64", seed=0, res_mode="max",
                 compile=True, max_backtrack=20, rel_tol=0.0, kan=True, state_feats=1, snet=False, nd_init=1500, **kw):
        kw.setdefault("history", 40)
        super().__init__(mesh_path, **kw)
        self._patch_bc()
        torch.manual_seed(seed)
        M, dev = self.M, self.M.dev
        n = M.n
        self.ndt = torch.float32 if net_dtype == "float32" else torch.float64
        self.compile_enabled = bool(compile and dev.type == "cuda")
        self.max_backtrack = max_backtrack
        self.rel_tol = rel_tol
        self.multi_warm = True
        self.state_feats = state_feats
        self.snet = bool(snet)
        self.nd_init = int(nd_init)
        self.s_converged = True
        if self.compile_enabled:
            torch.autograd.graph.set_override_stale_capture_stream(True)
        e = torch.cat([M.T[:, [0, 1]], M.T[:, [1, 2]], M.T[:, [2, 0]]], 0)
        e = torch.cat([e, e.flip(1)], 0)
        e = torch.unique(e, dim=0)
        mesh = SimpleNamespace(n_nodes=n, t=dict(senders=e[:, 0], receivers=e[:, 1], nodes=M.nodes))
        self.graph = make_graph(mesh, self.ndt)
        x = M.nodes
        xn = 2.0 * (x - x.min(0).values) / (x.max(0).values - x.min(0).values) - 1.0
        self._xn = xn
        xf = self._bc_feat(xn)
        self.net = GKAN(xf.shape[1] + state_feats, 2, neurons=neurons, mpnn=mpnn, degree=degree, kan=kan).to(dev, self.ndt)
        self._net_fn = torch.compile(self.net, fullgraph=False) if self.compile_enabled else self.net
        self._pot_fn = torch.compile(self._pot_u_body) if self.compile_enabled else self._pot_u_body
        I = self.Iu
        I["xfeat"] = xf
        I["sfeat"] = torch.zeros(n, state_feats, dtype=F64, device=dev)
        I["zprev"] = torch.zeros(n, 2, dtype=F64, device=dev)
        I["base"] = torch.zeros(n, 2, dtype=F64, device=dev)
        self._z_cur = torch.zeros(n, 2, dtype=F64, device=dev)
        self._z_ready = True
        self._res_out = torch.zeros(3, dtype=F64, device=dev)
        self._res_graph = None
        self._n_free = int(((M.mask_x > 0).sum() + (M.mask_y > 0).sum()).item())
        self._h_l2 = torch.sqrt((M.h ** 2).sum())
        self._inv_sh = 1.0 / (E * core.UMAX / core.HEIGHT * M.h)
        self._inv_sl2 = 1.0 / (E * core.UMAX / core.HEIGHT * self._h_l2)
        self._res_fn = torch.compile(self._res_body) if self.compile_enabled else self._res_body
        self.uopt = FusedLBFGS(self.net, self._loss_u, I, kw["history"])
        self.jacobi = False
        self.res_mode = res_mode
        self.n_params = self.uopt.n
        self.n_params_s = 0
        if self.snet:
            self.net_d = GKAN(5, 1, neurons=neurons, mpnn=mpnn, degree=degree, kan=kan).to(dev, self.ndt)
            self._net_d_fn = torch.compile(self.net_d, fullgraph=False) if self.compile_enabled else self.net_d
            self._pot_s_fn = torch.compile(self._pot_s_body) if self.compile_enabled else self._pot_s_body
            self.Is = dict(
                P=torch.zeros(M.ne, dtype=F64, device=dev),
                f=torch.zeros(M.ne, dtype=F64, device=dev),
                c=torch.zeros(n, dtype=F64, device=dev),
                dfeat=torch.zeros(n, 5, dtype=self.ndt, device=dev),
                e0=torch.zeros((), dtype=F64, device=dev),
                scale=torch.tensor(1.0 / (core.GC * core.HEIGHT), dtype=F64, device=dev),
            )
            self.sopt = FusedLBFGS(self.net_d, self._loss_s_net, self.Is, 20)
            self.n_params_s = self.sopt.n

    def _patch_bc(self):
        pass

    def _bc_feat(self, xn):

        M = self.M
        is_top = torch.zeros(M.n, dtype=F64, device=M.dev)
        is_top[M.top] = 1.0
        fixed = (M.mask_y == 0).double() * (1.0 - is_top)
        return torch.cat([xn, is_top[:, None], fixed[:, None]], 1)

    def _state_feat(self):

        if self.state_feats == 1:
            return self.s[:, None]
        M = self.M
        p = M.scatter_nodes((M.area * self.eq / 3.0)[:, None].expand(-1, 3)) / M.lumped
        return torch.stack([self.s, p / (p + core.SY0 / core.E)], 1)

    def _out(self, I):
        feat = torch.cat([I["xfeat"], I["sfeat"]], 1).to(self.ndt)
        return self._net_fn(feat, self.graph).double()

    def _z(self, I):
        return I["zprev"] + self._out(I) - I["base"]

    def _pot_u_body(self, ux, uy, g, ep, ep33, eq):
        return self.M.pot_u(ux, uy, g, ep, ep33, eq)

    def _loss_u(self, I):
        M = self.M
        z = self._z(I)
        self._z_cur.copy_(z.detach())
        ux = core.UMAX * z[:, 0] * M.mask_x
        uy = I["bc"] + core.UMAX * z[:, 1] * M.mask_y
        return self._pot_fn(ux, uy, I["g"], I["ep"], I["ep33"], I["eq"]) * I["scale"]

    def fields(self):
        M = self.M
        if self._z_ready:
            z = self._z_cur
        else:
            with torch.no_grad():
                z = self._z(self.Iu)
        return core.UMAX * z[:, 0] * M.mask_x, self.Iu["bc"] + core.UMAX * z[:, 1] * M.mask_y

    def zu(self):
        if self._z_ready:
            return self._z_cur.reshape(-1).clone()
        with torch.no_grad():
            return self._z(self.Iu).reshape(-1).clone()

    def set_pc(self):
        self.Iu["pc"].fill_(1.0)

    def _res_body(self):

        M, I = self.M, self.Iu
        ux = core.UMAX * self._z_cur[:, 0] * M.mask_x
        uy = I["bc"] + core.UMAX * self._z_cur[:, 1] * M.mask_y
        eps = M.strain(ux, uy)
        ep, ep33, _ = M.return_map(eps, I["ep"], I["ep33"], I["eq"])
        ee11, ee22, ee12, ee33 = eps[:, 0] - ep[:, 0], eps[:, 1] - ep[:, 1], eps[:, 2] - ep[:, 2], -ep33
        tr = ee11 + ee22 + ee33
        ag = M.area * I["g"]
        s11 = ag * (2.0 * core.G * ee11 + core.LAM * tr)
        s22 = ag * (2.0 * core.G * ee22 + core.LAM * tr)
        s12 = ag * (2.0 * core.G * ee12)
        fx = s11[:, None] * M.gx + s12[:, None] * M.gy
        fy = s22[:, None] * M.gy + s12[:, None] * M.gx
        gx = M.scatter_nodes(fx) * M.mask_x
        gy = M.scatter_nodes(fy) * M.mask_y
        lx = gx * self._inv_sh
        ly = gy * self._inv_sh
        res_max = torch.maximum(lx.abs().max(), ly.abs().max())
        res_l2 = torch.sqrt((gx * gx + gy * gy).sum()) * self._inv_sl2
        res_rms = torch.sqrt((lx * lx + ly * ly).sum() / float(self._n_free))
        self._res_out.copy_(torch.stack([res_max, res_l2, res_rms]))

    def _eval_res(self, z=None):
        if z is not None:
            self._z_cur.copy_(z)
        if self.M.dev.type == "cuda":
            if self._res_graph is None:
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        with torch.no_grad():
                            self._res_fn()
                torch.cuda.current_stream().wait_stream(s)
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr):
                    with torch.no_grad():
                        self._res_fn()
                self._res_graph = gr
            self._res_graph.replay()
        else:
            with torch.no_grad():
                self._res_fn()
        self.res_max, self.res_l2, self.res_rms = self._res_out.tolist()
        return {"l2": self.res_l2, "rms": self.res_rms}.get(self.res_mode, self.res_max)

    def _res_u(self):
        return self._eval_res(None)

    def solve_u(self, V, guess=None, tol=None, max_iter=None):
        M, I = self.M, self.Iu
        tol = self.tol_u if tol is None else tol
        max_iter = self.u_max_iter if max_iter is None else max_iter
        bc = torch.zeros(M.n, dtype=F64, device=M.dev)
        bc[M.top] = V * M.topw
        I["bc"].copy_(bc)
        I["g"].copy_(M.g_mean(self.s))
        I["ep"].copy_(self.ep)
        I["ep33"].copy_(self.ep33)
        I["eq"].copy_(self.eq)
        I["sfeat"].copy_(self._state_feat())
        if guess is None:
            cands = [self.zu()]
        elif isinstance(guess, (list, tuple)):
            cands = list(guess)
        else:
            cands = [guess]
        best_r, best_z = float("inf"), None
        for c in cands:
            cv = c.view(-1, 2)
            r0 = self._eval_res(cv)
            if r0 < best_r:
                best_r, best_z = r0, cv
        self._z_cur.copy_(best_z)
        I["zprev"].copy_(best_z)
        self._z_ready = True
        self.res_u_last = best_r
        if best_r < tol:
            return True
        with torch.no_grad():
            I["base"].copy_(self._out(I))
        done = [False]

        def check():
            r = self._eval_res(None)
            self.res_u_last = r
            done[0] = r < tol
            return done[0]
        budget = max_iter if not self.first["u"] else max(max_iter, 4000)
        self.first["u"] = False
        it, ne, _ = self.uopt.run(budget, self.rel_tol, max_backtrack=self.max_backtrack, keep_history=True,
                                  check=check, check_every=self.check_every, check_first=False)
        self.evals[0] += max(ne, 1)
        self.iters[0] += it
        if not done[0]:
            check()
        return done[0]

    def _d_field(self, I):
        z = self._net_d_fn(I["dfeat"], self.graph).double().squeeze(-1)
        return I["c"] + (1.0 - I["c"]) * torch.sigmoid(z - 4.0)

    def _pot_s_body(self, s, P, f):
        M = self.M
        se = s[M.T]
        q1 = (se * (M.Kg * se[:, None, :]).sum(2)).sum(1)
        q2 = (se * (M.Me * se[:, None, :]).sum(2)).sum(1)
        lin = (2.0 * P * M.area / 3.0 * se.sum(1)).sum()
        return 0.5 * (f * core.GC * core.L0 * q1 + (2.0 * P + f * core.GC / core.L0) * q2).sum() - lin

    def _loss_s_net(self, I):
        return (self._pot_s_fn(self._d_field(I), I["P"], I["f"]) - I["e0"]) * I["scale"]

    def projected_s_res(self, s_cand, P, f, s_in):

        M = self.M
        with torch.no_grad():
            x = torch.clamp(torch.maximum(s_cand.detach(), s_in), 0.0, 1.0)
            se = x[M.T]
            ks = (M.Kg * se[:, None, :]).sum(2)
            ms = (M.Me * se[:, None, :]).sum(2)
            loc = ((f * core.GC * core.L0)[:, None] * ks
                   + (2.0 * P + f * core.GC / core.L0)[:, None] * ms
                   - (2.0 * P * M.area / 3.0)[:, None])
            grad = M.scatter_nodes(loc)
            diag = M.s_diag(P, f)
            step = x - torch.maximum(torch.minimum(x - grad / diag, torch.ones_like(x)), s_in)
            mask = x >= 0.999
            return float(torch.where(mask, torch.zeros_like(step), step).abs().max())

    def solve_s(self, P, f, tol=None, max_iter=None, s_in=None):
        if not self.snet:
            return super().solve_s(P, f, tol=tol, max_iter=max_iter)
        M, I = self.M, self.Is
        s_in = self.s if s_in is None else s_in
        tol = self.tol_s if tol is None else tol
        max_iter = self.s_max_iter if max_iter is None else max_iter
        cset = (s_in >= 0.999).double()
        f_nodal = M.scatter_nodes((M.area * f / 3.0)[:, None].expand(-1, 3)) / M.lumped
        feats = torch.stack([self._xn[:, 0], self._xn[:, 1], s_in, cset, f_nodal], 1).to(self.ndt)
        I["P"].copy_(P)
        I["f"].copy_(f)
        I["c"].copy_(cset)
        I["dfeat"].copy_(feats)
        with torch.no_grad():
            I["e0"].copy_(self._pot_s_body(cset, P, f))
        first = self.first["s"]
        if not first:
            r_in = self.projected_s_res(s_in, P, f, s_in)
            if r_in <= tol:
                self.res_s_last = r_in
                self.s_converged = True
                return s_in
        budget = max(max_iter, self.nd_init) if first else max_iter
        self.first["s"] = False
        done = [False]

        def check():
            with torch.no_grad():
                cand = self._d_field(I)
            r = self.projected_s_res(cand, P, f, s_in)
            self.res_s_last = r
            done[0] = r <= tol
            return done[0]
        it, ne, _ = self.sopt.run(budget, 0.0, max_backtrack=self.max_backtrack, keep_history=True,
                                  check=check, check_every=self.check_every, check_first=False)
        self.evals[1] += max(ne, 1)
        self.iters[1] += it
        if not done[0]:
            check()
        self.s_converged = done[0]
        with torch.no_grad():
            return self._d_field(I)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--mesh", default="data/meshes_epf/sent_h010.msh")
    ap.add_argument("--cycles", type=int, default=800)
    ap.add_argument("--stop-da", type=float, default=0.41)
    ap.add_argument("--tol-u", type=float, default=1e-2)
    ap.add_argument("--tol-s", type=float, default=1e-4)
    ap.add_argument("--u-max-iter", type=int, default=3000)
    ap.add_argument("--s-max-iter", type=int, default=2000)
    ap.add_argument("--neurons", type=int, default=32)
    ap.add_argument("--mpnn", type=int, default=2)
    ap.add_argument("--degree", type=int, default=3)
    ap.add_argument("--net-dtype", default="float64")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--res-mode", default="max", choices=["max", "l2", "rms"])
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--history", type=int, default=40)
    ap.add_argument("--max-backtrack", type=int, default=20)
    ap.add_argument("--rel-tol", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-kan", action="store_true")
    a = ap.parse_args()
    sol = GKANEPF(a.mesh, res_mode=a.res_mode, neurons=a.neurons, mpnn=a.mpnn, degree=a.degree, net_dtype=a.net_dtype,
                  seed=a.seed, kan=not a.no_kan,
                  tol_u=a.tol_u, tol_s=a.tol_s, u_max_iter=a.u_max_iter, s_max_iter=a.s_max_iter,
                  compile=not a.no_compile, history=a.history, max_backtrack=a.max_backtrack, rel_tol=a.rel_tol)
    sol.jacobi_s = True
    print(f"GKAN parameters: {sol.n_params}", flush=True)
    rows, summ = sol.run(a.out, cycles=a.cycles, stop_da=a.stop_da, resume=not a.no_resume, log=lambda s: print(s, flush=True))
    print(json.dumps(summ))

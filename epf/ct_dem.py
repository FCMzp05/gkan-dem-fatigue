from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cyc.gkan import GKAN, make_graph
from epf.ct_xie import CTXie
from epf.optim import FusedLBFGS

F64 = torch.float64


class Nodal(torch.nn.Module):


    def __init__(self, n, pc):
        super().__init__()
        self.z = torch.nn.Parameter(torch.zeros(n, 2, dtype=F64))
        self.register_buffer("pc", pc)

    def forward(self, feat, graph):
        return self.z * self.pc


class SField(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.z = torch.nn.Parameter(torch.zeros(n, dtype=F64))


class CTDEM(CTXie):
    def __init__(self, mesh_path, jump=100, par=None, solver="gkan", neurons=32, mpnn=2, degree=3, net_dtype="float64", seed=0,
                 tol_u=3e-3, tol_s=1e-4, u_max_iter=3000, s_max_iter=3000, check_every=10, history=20, sigma_ref=161.0,
                 phase="lbfgs", nsub_fixed=None, device="cuda", feat="polar", res_mode="rel", newton=4, stall_window=0,
                 stall_gain=0.95, compile=True, max_backtrack=12, rel_tol=1e-11, kan=True, s_dtype=None, nd_init=1500):
        super().__init__(mesh_path, jump, par)
        self.solver_kind, self.tol_u, self.tol_s = solver, tol_u, tol_s
        self.u_max_iter, self.s_max_iter, self.check_every = u_max_iter, s_max_iter, check_every
        self.phase, self.sigma_ref, self.nsub_fixed, self.res_mode = phase, sigma_ref, nsub_fixed, res_mode
        self.newton, self.stall_window, self.stall_gain, self.stalled = newton, stall_window, stall_gain, 0
        self.max_backtrack, self.rel_tol, self.nd_init = max_backtrack, rel_tol, int(nd_init)
        torch.manual_seed(seed)
        dev = self.dev = torch.device(device)
        T_ = lambda a, dt=F64: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)
        p = self.p
        n, ne = self.n, self.ne
        self.t_T = T_(self.T, torch.long)
        self.t_A, self.t_gx, self.t_gy = T_(self.A), T_(self.gx), T_(self.gy)
        self.t_Kg0, self.t_Me0 = T_(self.Kg0), T_(self.Me0)
        self.t_unit = T_(self.unit_load.reshape(n, 2))
        mask = np.ones((n, 2))
        mask[self.fix_node] = 0.0
        self.t_mask = T_(mask)
        lump = np.zeros(n)
        np.add.at(lump, self.T.ravel(), np.repeat(self.A / 3.0, 3))
        self.t_h = T_(np.sqrt(lump))
        self.t_free = self.t_mask.reshape(-1) > 0
        self.n_free = int(self.t_free.sum())
        self.t_lump = T_(lump)
        self.factor_u()
        Fmax = p["F3D"] / p["thick"]
        self.gel = np.ones(ne)
        u_el = self.solve_u(Fmax / self.L_contact, np.zeros((ne, 3)), np.zeros(ne))
        self.U0 = float(np.abs(u_el).max())
        x = self.X
        xn = 2.0 * (x - x.min(0)) / (x.max(0) - x.min(0)) - 1.0
        self.t_xn = T_(xn)
        pin = np.zeros(n)
        pin[np.unique(self.edges_up)] = 1.0
        pin[np.unique(self.edges_lo)] = -1.0
        fixf = np.zeros(n)
        fixf[self.fix_node] = 1.0
        self.ndt = torch.float32 if net_dtype == "float32" else torch.float64
        s_dtype_eff = net_dtype if s_dtype is None else s_dtype
        self.sdt = torch.float32 if s_dtype_eff == "float32" else torch.float64
        z = lambda *s: torch.zeros(*s, dtype=F64, device=dev)
        I = dict(g=z(ne), ep=z(ne, 3), ep33=z(ne), peq=z(ne), al=z(ne, 3), al33=z(ne), tline=z(()), zprev=z(n, 2), base=z(n, 2),
                 sfeat=z(n, 1), scale=z(()))
        feats = [xn, pin[:, None], fixf[:, None]]
        if feat == "polar":
            tx, ty = p["tip"]
            dx, dy = x[:, 0] - tx, x[:, 1] - ty
            r = np.hypot(dx, dy)
            th = np.arctan2(dy, dx)
            feats += [(np.log10(r + 0.05) + 0.3)[:, None] / 1.0, np.cos(th)[:, None], np.sin(th)[:, None]]
            for c in (p["pin_up"], p["pin_lo"]):
                d = np.hypot(x[:, 0] - c[0], x[:, 1] - c[1])
                feats += [(np.log10(np.maximum(d - p["pin_r"], 0.0) + 0.1) + 0.5)[:, None]]
        I["xfeat"] = T_(np.concatenate(feats, 1))
        I["scale"].fill_(1.0 / (self.sigma_ref * self.U0 * float(self.A.sum()) ** 0.5 * 1e-0))
        self.Iu = I
        mesh_g = None
        if solver == "gkan" or phase == "snet":
            e = torch.cat([self.t_T[:, [0, 1]], self.t_T[:, [1, 2]], self.t_T[:, [2, 0]]], 0)
            e = torch.cat([e, e.flip(1)], 0)
            e = torch.unique(e, dim=0)
            mesh_g = SimpleNamespace(n_nodes=n, t=dict(senders=e[:, 0], receivers=e[:, 1], nodes=T_(self.X)))
        if solver == "gkan":
            self.graph = make_graph(mesh_g, self.ndt)
            self.net = GKAN(I["xfeat"].shape[1] + 1, 2, neurons=neurons, mpnn=mpnn, degree=degree, kan=kan).to(dev, self.ndt)
        else:
            self.graph = None
            self.net = Nodal(n, torch.ones(n, 2, dtype=F64)).to(dev)
        self._net_fn, self._pot_fn = self.net, self.pot
        self._compiled = bool(compile)
        if self._compiled:
            torch.autograd.graph.set_override_stale_capture_stream(True)
            self._net_fn = torch.compile(self.net)
            self._pot_fn = torch.compile(self.pot)
        self._z_cur = z(n, 2)
        self._res_out = z(3)
        self._res_graph = None
        self._res_fn = torch.compile(self._res_body) if self._compiled else self._res_body
        self.uopt = FusedLBFGS(self.net, self._loss_u, I, history)
        self.n_params = self.uopt.n
        if phase == "snet":
            self.graph_s = make_graph(mesh_g, self.sdt)
            self.net_d = GKAN(5, 1, neurons=neurons, mpnn=mpnn, degree=degree, kan=kan).to(dev, self.sdt)
            self._net_d_fn = torch.compile(self.net_d) if self._compiled else self.net_d
            self._pot_s_fn = torch.compile(self._pot_s_body) if self._compiled else self._pot_s_body
            self.sf = None
            self.Is = dict(
                D=z(ne), f=z(ne), c=z(n), e0=z(()),
                dfeat=torch.zeros(n, 5, dtype=self.sdt, device=dev),
                scale=z(()),
            )
            self.Is["scale"].fill_(1.0 / (p["l0"] * 10.0))
            self.sopt = FusedLBFGS(self.net_d, self._loss_s_net, self.Is, min(history, 20))
            self.n_params_s = self.sopt.n
        else:
            self.graph_s = None
            self.net_d = None
            self._net_d_fn = None
            self._pot_s_fn = None
            self.sf = SField(n).to(dev)
            self.Is = dict(D=z(ne), f=z(ne), scale=z(()), pc=torch.ones(n, dtype=F64, device=dev))
            self.Is["scale"].fill_(1.0 / p["l0"])
            self.sopt = FusedLBFGS(self.sf, self._loss_s, self.Is, history)
            self.n_params_s = self.sopt.n
        self.evals, self.iters = [0, 0], [0, 0]
        self.first = {"u": True, "s": True}
        self.res_last = dict(u=float("nan"), s=float("nan"))
        self.zstore = {}
        self.zstore_prev = {}
        self.res_max_u = 0.0
        self.unfinished = 0
        import os
        self.verbose = os.environ.get("CT_VERBOSE", "0") == "1"

    def sig_y(self, pq):
        return self.p["sy0"] + self.p["Qinf"] * (1.0 - torch.exp(-self.p["b"] * pq))

    def dsig_y(self, pq):
        return self.p["Qinf"] * self.p["b"] * torch.exp(-self.p["b"] * pq)

    def psi_p(self, pq):
        Q, b, sy0 = self.p["Qinf"], self.p["b"], self.p["sy0"]
        return sy0 * pq + Q * (pq + (torch.exp(-b * pq) - 1.0) / b)

    def t_strain(self, u):
        a, b = u[:, 0][self.t_T], u[:, 1][self.t_T]
        return torch.stack([(a * self.t_gx).sum(1), (b * self.t_gy).sum(1), 0.5 * ((a * self.t_gy).sum(1) + (b * self.t_gx).sum(1))], 1)

    def rmap(self, eps, ep, ep33, peq, al, al33, newton=12):

        G, lam, C, gam = self.G, self.lam, self.p["C"], self.p["gam"]
        ee11, ee22, ee12, ee33 = eps[:, 0] - ep[:, 0], eps[:, 1] - ep[:, 1], eps[:, 2] - ep[:, 2], -ep33
        tr = ee11 + ee22 + ee33
        s11, s22, s33, s12 = 2 * G * ee11 + lam * tr, 2 * G * ee22 + lam * tr, 2 * G * ee33 + lam * tr, 2 * G * ee12
        pm = (s11 + s22 + s33) / 3.0
        s11, s22, s33 = s11 - pm, s22 - pm, s33 - pm
        a11, a22, a12, a33 = al[:, 0], al[:, 1], al[:, 2], al33

        def eq_norm(x11, x22, x33, x12):
            return torch.sqrt((1.5 * (x11 ** 2 + x22 ** 2 + x33 ** 2 + 2 * x12 ** 2)).clamp_min(0.0))

        xeq0 = eq_norm(s11 - a11, s22 - a22, s33 - a33, s12 - a12)
        ftr = xeq0 - self.sig_y(peq)
        act = (ftr > 0.0) & (xeq0 > 1e-12)
        D = (ftr / (3 * G + C + self.dsig_y(peq))).clamp_min(0.0)
        sy0, Qinf, b_v = self.p["sy0"], self.p["Qinf"], self.p["b"]
        for _ in range(newton):
            a = (1.0 - gam * D).clamp_min(0.0)
            X11, X22, X33, X12 = s11 - a * a11, s22 - a * a22, s33 - a * a33, s12 - a * a12
            xe = eq_norm(X11, X22, X33, X12).clamp_min(1e-12)
            eb = torch.exp(-b_v * (peq + D))
            sy = sy0 + Qinf * (1.0 - eb)
            dsy = Qinf * b_v * eb
            F = xe - D * (3 * G + C) - sy
            xdx = X11 * a11 + X22 * a22 + X33 * a33 + 2 * X12 * a12
            dF = (1.5 * gam * xdx / xe * (a > 0)).clamp_max(0.5 * (3 * G + C)) - (3 * G + C) - dsy
            D = (D - F / dF).clamp_min(0.0)
        D = torch.where(act, D, torch.zeros_like(D))
        a = (1.0 - gam * D).clamp_min(0.0)
        X11, X22, X33, X12 = s11 - a * a11, s22 - a * a22, s33 - a * a33, s12 - a * a12
        xe = eq_norm(X11, X22, X33, X12)
        inv = torch.where(xe > 1e-12, 1.5 / xe.clamp_min(1e-300), torch.zeros_like(xe))
        n11, n22, n33, n12 = X11 * inv, X22 * inv, X33 * inv, X12 * inv
        kin = 2.0 / 3.0 * C
        dep = torch.stack([D * n11, D * n22, D * n12], 1)
        dep33 = D * n33
        ep_n, ep33_n, peq_n = ep + dep, ep33 + dep33, peq + D
        al_n = torch.stack([a * a11 + kin * D * n11, a * a22 + kin * D * n22, a * a12 + kin * D * n12], 1)
        al33_n = a * a33 + kin * D * n33
        return ep_n, ep33_n, peq_n, al_n, al33_n, D, dep, dep33

    def pot(self, u, I):

        eps = self.t_strain(u)
        with torch.no_grad():
            ep_n, ep33_n, peq_n, al_n, al33_n, D, dep, dep33 = self.rmap(eps, I["ep"], I["ep33"], I["peq"], I["al"], I["al33"], newton=self.newton)
            dpsi = self.psi_p(peq_n) - self.psi_p(I["peq"])
            dd = dep[:, 0] ** 2 + dep[:, 1] ** 2 + dep33 ** 2 + 2 * dep[:, 2] ** 2
            ad = I["al"][:, 0] * dep[:, 0] + I["al"][:, 1] * dep[:, 1] + I["al33"] * dep33 + 2 * I["al"][:, 2] * dep[:, 2]
            extra = dpsi + self.p["C"] / 3.0 * dd + (1.0 - self.p["gam"] * D).clamp_min(0.0) * ad
        ee11, ee22, ee12, ee33 = eps[:, 0] - ep_n[:, 0], eps[:, 1] - ep_n[:, 1], eps[:, 2] - ep_n[:, 2], -ep33_n
        tr = ee11 + ee22 + ee33
        W = 0.5 * self.lam * tr ** 2 + self.G * (ee11 ** 2 + ee22 ** 2 + ee33 ** 2 + 2 * ee12 ** 2)
        return (self.t_A * I["g"] * (W + extra)).sum() - I["tline"] * (self.t_unit * u).sum()

    def _out(self, I):
        feat = torch.cat([I["xfeat"], I["sfeat"]], 1).to(self.ndt)
        return self._net_fn(feat, self.graph).double()

    def _z(self, I):
        return I["zprev"] + self._out(I) - I["base"]

    def _u(self, z):
        return self.U0 * z * self.t_mask

    def _loss_u(self, I):
        z = self._z(I)
        self._z_cur.copy_(z.detach())
        return self._pot_fn(self._u(z), I) * I["scale"]

    def _res_body(self):
        I = self.Iu
        u = self._u(self._z_cur)
        eps = self.t_strain(u)
        ep_n, ep33_n = self.rmap(eps, I["ep"], I["ep33"], I["peq"], I["al"], I["al33"], newton=self.newton)[:2]
        ee11, ee22, ee12, ee33 = eps[:, 0] - ep_n[:, 0], eps[:, 1] - ep_n[:, 1], eps[:, 2] - ep_n[:, 2], -ep33_n
        tr = ee11 + ee22 + ee33
        ag = self.t_A * I["g"]
        s11 = ag * (2.0 * self.G * ee11 + self.lam * tr)
        s22 = ag * (2.0 * self.G * ee22 + self.lam * tr)
        s12 = ag * (2.0 * self.G * ee12)
        fx = s11[:, None] * self.t_gx + s12[:, None] * self.t_gy
        fy = s22[:, None] * self.t_gy + s12[:, None] * self.t_gx
        gx = torch.zeros(self.n, dtype=F64, device=self.dev).index_add_(0, self.t_T.reshape(-1), fx.reshape(-1)) - I["tline"] * self.t_unit[:, 0]
        gy = torch.zeros(self.n, dtype=F64, device=self.dev).index_add_(0, self.t_T.reshape(-1), fy.reshape(-1)) - I["tline"] * self.t_unit[:, 1]
        gx = gx * self.t_mask[:, 0]
        gy = gy * self.t_mask[:, 1]
        gf2 = (gx * gx + gy * gy).sum()
        ff2 = ((I["tline"] * self.t_unit * self.t_mask) ** 2).sum()
        res_rel = torch.sqrt(gf2 / ff2.clamp_min(1e-300))
        inv_sh = 1.0 / (self.sigma_ref * self.t_h)
        lx, ly = gx * inv_sh, gy * inv_sh
        res_rms = torch.sqrt((lx * lx + ly * ly).sum() / float(self.n_free))
        res_max = torch.maximum(lx.abs().max(), ly.abs().max())
        self._res_out.copy_(torch.stack([res_rel, res_rms, res_max]))

    def _eval_res(self, z=None):
        if z is not None:
            self._z_cur.copy_(z)
        if self.dev.type == "cuda":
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
        self.res_rel, self.res_rms, self.res_max = self._res_out.tolist()
        return self.res_rel if self.res_mode == "rel" else self.res_rms

    def _res_u(self):
        return self._eval_res(None)

    def _z_flat(self):
        with torch.no_grad():
            return self._z(self.Iu).clone()

    def _load_u_inputs(self, tline, st):
        I = self.Iu
        I["tline"].fill_(tline)
        I["g"].copy_(torch.as_tensor(self.gel, dtype=F64, device=self.dev))
        for k, v in zip(("ep", "ep33", "peq", "al", "al33"), st):
            I[k].copy_(torch.as_tensor(v, dtype=F64, device=self.dev))
        I["sfeat"].copy_(torch.as_tensor(self.s, dtype=F64, device=self.dev)[:, None])

    def solve_u_dem(self, tline, st, guess, cands=None):
        I = self.Iu
        t0 = time.perf_counter()
        self._load_u_inputs(tline, st)
        best_z = guess
        best_r = self._eval_res(best_z)
        if cands:
            for c in cands:
                rc = self._eval_res(c)
                if rc < best_r:
                    best_r = rc
                    best_z = c
        self.res_last["u"] = best_r
        if best_r < self.tol_u:
            self.tm["solve"] += time.perf_counter() - t0
            self.nsolve += 1
            self.res_max_u = max(self.res_max_u, best_r)
            if self.verbose:
                print(f"  u-solve t={tline * self.L_contact:.1f} it=0 evals=0 crit={best_r:.2e} rms={self.res_rms:.2e} rel={self.res_rel:.2e} "
                      f"done=True {time.perf_counter() - t0:.2f}s", flush=True)
            return best_z.clone()
        I["zprev"].copy_(best_z)
        with torch.no_grad():
            I["base"].copy_(self._out(I))
        done = [False]
        hist = [best_r]

        def check():
            r = self._res_u()
            self.res_last["u"] = r
            done[0] = r < self.tol_u
            hist.append(r)
            if not done[0] and self.stall_window and len(hist) > self.stall_window and r > self.stall_gain * hist[-1 - self.stall_window]:
                self.stalled += 1
                return True
            return done[0]

        budget = self.u_max_iter if not self.first["u"] else max(self.u_max_iter, 6000)
        self.first["u"] = False
        it, ne, _ = self.uopt.run(budget, self.rel_tol, max_backtrack=self.max_backtrack, keep_history=True, check=check, check_every=self.check_every, check_first=False)
        if not done[0]:
            r_end = self._res_u()
            self.res_last["u"] = r_end
            done[0] = r_end < self.tol_u
            if not done[0]:
                self.unfinished += 1
        torch.cuda.synchronize()
        self.tm["solve"] += time.perf_counter() - t0
        self.evals[0] += max(ne, 1)
        self.iters[0] += it
        self.nsolve += 1
        self.res_max_u = max(self.res_max_u, self.res_last["u"])
        if self.verbose:
            print(f"  u-solve t={tline * self.L_contact:.1f} it={it} evals={ne} crit={self.res_last['u']:.2e} rms={self.res_rms:.2e} rel={self.res_rel:.2e} "
                  f"done={done[0]} {time.perf_counter() - t0:.1f}s", flush=True)
        return self._z_cur.clone()

    def substep_load(self, t_prev, t_val):
        dt = t_val - t_prev
        nsub = self.nsub_fixed or max(1, int(np.ceil(abs(dt) / 50.0)))
        self.factor_u_gel()
        st = (self.ep, self.ep33, self.peq, self.al, self.al33)
        for k in range(1, nsub + 1):
            tcur = t_prev + dt * k / nsub
            key = (round(t_prev, 6), round(t_val, 6), k, nsub)
            cands = []
            if key in self.zstore:
                guess = self.zstore[key]
                if key in self.zstore_prev:
                    cands.append(2.0 * guess - self.zstore_prev[key])
                if getattr(self, "zlast", None) is not None and getattr(self, "key_last", None) in self.zstore_prev:
                    cands.append(guess + (self.zlast - self.zstore_prev[self.key_last]))
                if getattr(self, "zlast", None) is not None and self.tlast > 0:
                    cands.append(self.zlast * (tcur / self.tlast))
            elif getattr(self, "zlast", None) is not None and self.tlast > 0:
                guess = self.zlast * (tcur / self.tlast)
            else:
                guess = torch.zeros(self.n, 2, dtype=F64, device=self.dev)
            z = self.solve_u_dem(tcur / self.L_contact, st, guess, cands=cands)
            if key in self.zstore:
                self.zstore_prev[key] = self.zstore[key]
            self.zstore[key] = z.clone()
            self.zlast, self.tlast, self.key_last = z, tcur, key
            u = self._u(z)
            with torch.no_grad():
                eps = self.t_strain(u)
                t0 = time.perf_counter()
                new = self.rmap(eps, *[torch.as_tensor(v, dtype=F64, device=self.dev) for v in st], newton=self.newton)[:5]
                self.tm["rmap"] += time.perf_counter() - t0
            st = tuple(x.cpu().numpy().copy() for x in new)
        self.ep, self.ep33, self.peq, self.al, self.al33 = st
        self.u = u.cpu().numpy().reshape(-1).copy()

    def factor_u_gel(self):

        self.gel = self.g_el()

    def _d_field(self, I):
        z = self._net_d_fn(I["dfeat"], self.graph_s).double().squeeze(-1)
        return I["c"] + (1.0 - I["c"]) * torch.sigmoid(z - 4.0)

    def _pot_s_body(self, s, D, f):
        se = s[self.t_T]
        q1 = torch.einsum("ei,eij,ej->e", se, self.t_Kg0, se)
        q2 = torch.einsum("ei,eij,ej->e", se, self.t_Me0, se)
        lin = (2.0 * D * self.t_A / 3.0 * se.sum(1)).sum()
        l0 = self.p["l0"]
        return 0.5 * (f * l0 * q1 + (2.0 * D + f / l0) * q2).sum() - lin

    def _loss_s_net(self, I):
        return (self._pot_s_fn(self._d_field(I), I["D"], I["f"]) - I["e0"]) * I["scale"]

    def projected_s_res(self, s_cand, D, f, s_in):
        with torch.no_grad():
            x = torch.clamp(torch.maximum(s_cand.detach(), s_in), 0.0, 1.0)
            se = x[self.t_T]
            ks = torch.einsum("eij,ej->ei", self.t_Kg0, se)
            ms = torch.einsum("eij,ej->ei", self.t_Me0, se)
            l0 = self.p["l0"]
            loc = (f * l0)[:, None] * ks + (2.0 * D + f / l0)[:, None] * ms - (2.0 * D * self.t_A / 3.0)[:, None]
            grad = torch.zeros(self.n, dtype=F64, device=self.dev).index_add_(0, self.t_T.reshape(-1), loc.reshape(-1))
            dk = torch.diagonal(self.t_Kg0, dim1=1, dim2=2)
            dm = torch.diagonal(self.t_Me0, dim1=1, dim2=2)
            dloc = (f * l0)[:, None] * dk + (2.0 * D + f / l0)[:, None] * dm
            diag = torch.zeros(self.n, dtype=F64, device=self.dev).index_add_(0, self.t_T.reshape(-1), dloc.reshape(-1)).clamp_min(1e-30)
            step = x - torch.clamp(torch.maximum(x - grad / diag, s_in), 0.0, 1.0)
            mask = x >= 0.999
            return float(torch.where(mask, torch.zeros_like(step), step).abs().max())

    def _loss_s(self, I):
        se = (self.sf.z * I["pc"])[self.t_T]
        q1 = torch.einsum("ei,eij,ej->e", se, self.t_Kg0, se)
        q2 = torch.einsum("ei,eij,ej->e", se, self.t_Me0, se)
        lin = (2.0 * I["D"] * self.t_A / 3.0 * se.sum(1)).sum()
        l0 = self.p["l0"]
        return (0.5 * (I["f"] * l0 * q1 + (2.0 * I["D"] + I["f"] / l0) * q2).sum() - lin) * I["scale"]

    def solve_phase(self):
        if self.phase == "snet":
            t0 = time.perf_counter()
            p, I = self.p, self.Is
            f = self.fdeg(self.abar)
            D = self.HI / p["GcI"] + self.HII / p["GcII"] + self.plastic_energy(self.peq) / p["GcII"]
            tt = lambda a: torch.as_tensor(a, dtype=F64, device=self.dev)
            D_t, f_t, s_in = tt(D), tt(f), tt(self.s)
            cset = (s_in >= 0.999).double()
            f_nodal = torch.zeros(self.n, dtype=F64, device=self.dev).index_add_(
                0, self.t_T.reshape(-1), (self.t_A * f_t / 3.0)[:, None].expand(-1, 3).reshape(-1)
            ) / self.t_lump.clamp_min(1e-30)
            feats = torch.stack([self.t_xn[:, 0], self.t_xn[:, 1], s_in, cset, f_nodal], 1).to(self.sdt)
            I["D"].copy_(D_t)
            I["f"].copy_(f_t)
            I["c"].copy_(cset)
            I["dfeat"].copy_(feats)
            with torch.no_grad():
                I["e0"].copy_(self._pot_s_body(cset, D_t, f_t))
            first = self.first["s"]
            if not first:
                r_in = self.projected_s_res(s_in, D_t, f_t, s_in)
                if r_in <= self.tol_s:
                    self.res_last["s"] = r_in
                    self.tm["phase"] += time.perf_counter() - t0
                    return
            budget = max(self.s_max_iter, self.nd_init) if first else self.s_max_iter
            self.first["s"] = False
            done = [False]

            def check():
                with torch.no_grad():
                    cand = self._d_field(I)
                r = self.projected_s_res(cand, D_t, f_t, s_in)
                self.res_last["s"] = r
                done[0] = r <= self.tol_s
                return done[0]

            theta_bak = self.sopt.theta.detach().clone()
            it, ne, _ = self.sopt.run(budget, 0.0, max_backtrack=self.max_backtrack, keep_history=True,
                                      check=check, check_every=self.check_every, check_first=False)
            if not bool(torch.isfinite(self.sopt.theta).all().item()):
                with torch.no_grad():
                    self.sopt.theta.copy_(theta_bak)
                self.sopt.reset_memory()
            if not done[0]:
                check()
            self.evals[1] += max(ne, 1)
            self.iters[1] += it
            with torch.no_grad():
                snew = self._d_field(I).cpu().numpy().copy()
            bad = ~np.isfinite(snew)
            snew[bad] = self.s[bad]
            self.s = np.clip(np.maximum(snew, self.s), 0.0, 1.0)
            self.tm["phase"] += time.perf_counter() - t0
            return
        if self.phase != "lbfgs":
            return super().solve_phase()
        t0 = time.perf_counter()
        p, I = self.p, self.Is
        f = self.fdeg(self.abar)
        D = self.HI / p["GcI"] + self.HII / p["GcII"] + self.plastic_energy(self.peq) / p["GcII"]
        tt = lambda a: torch.as_tensor(a, dtype=F64, device=self.dev)
        I["D"].copy_(tt(D))
        I["f"].copy_(tt(f))
        dk = torch.diagonal(self.t_Kg0, dim1=1, dim2=2)
        dm = torch.diagonal(self.t_Me0, dim1=1, dim2=2)
        loc = (I["f"] * p["l0"])[:, None] * dk + (2.0 * I["D"] + I["f"] / p["l0"])[:, None] * dm
        diag = torch.zeros(self.n, dtype=F64, device=self.dev).index_add_(0, self.t_T.reshape(-1), loc.reshape(-1))
        I["pc"].copy_(torch.sqrt(diag.median() / diag))
        s0 = tt(self.s)
        self.sf.z.data.copy_(s0 / I["pc"])
        self.sopt.theta.copy_(s0 / I["pc"])
        done = [False]
        calls = [0]

        def check():
            calls[0] += 1
            if calls[0] == 1:
                self.sopt.evaluate()
            r = float((self.sopt.g.abs() / (I["pc"] * I["scale"] * diag)).max())
            self.res_last["s"] = r
            done[0] = r < self.tol_s
            return done[0]

        budget = self.s_max_iter if not self.first["s"] else max(self.s_max_iter, 6000)
        self.first["s"] = False
        it, ne, _ = self.sopt.run(budget, 0.0, keep_history=True, check=check, check_every=self.check_every, check_first=True)
        if not done[0]:
            check()
        self.evals[1] += max(ne, 1)
        self.iters[1] += it
        snew = (self.sopt.theta * I["pc"]).cpu().numpy().copy()
        bad = ~np.isfinite(snew)
        snew[bad] = self.s[bad]
        self.s = np.clip(np.maximum(snew, self.s), 0.0, 1.0)
        self.tm["phase"] += time.perf_counter() - t0

    def save(self, path, cycle, rows):
        import os, shutil
        for suf in ("", ".dem.pt"):
            if os.path.exists(str(path) + suf) and np.all(np.isfinite(self.s)) and np.all(np.isfinite(self.peq)):
                shutil.copyfile(str(path) + suf, str(path) + suf + ".prev")
        super().save(path, cycle, rows)
        torch.save(dict(theta=self.uopt.theta.clone(),
                        theta_s=self.sopt.theta.clone() if self.phase == "snet" else None,
                        phase=self.phase,
                        zstore=self.zstore, zstore_prev=self.zstore_prev,
                        zlast=getattr(self, "zlast", None), tlast=getattr(self, "tlast", 0.0), key_last=getattr(self, "key_last", None),
                        evals=self.evals, iters=self.iters, first=self.first, nsolve=self.nsolve,
                        unfinished=self.unfinished, stalled=self.stalled),
                   str(path) + ".dem.pt")

    def load(self, path):
        out = super().load(path)
        st = torch.load(str(path) + ".dem.pt", map_location=self.dev)
        self.uopt.theta.copy_(st["theta"])
        if self.phase == "snet" and st.get("theta_s") is not None:
            self.sopt.theta.copy_(st["theta_s"])
        self.zstore, self.zlast, self.tlast = st["zstore"], st["zlast"], st["tlast"]
        self.zstore_prev = st.get("zstore_prev", {})
        self.key_last = st.get("key_last", None)
        self.evals, self.iters, self.first, self.nsolve = st["evals"], st["iters"], st["first"], st["nsolve"]
        self.unfinished = st["unfinished"]
        self.stalled = st.get("stalled", 0)
        return out

    def row_extra(self):
        r = dict(evals_u=self.evals[0], evals_s=self.evals[1], iters_u=self.iters[0], iters_s=self.iters[1],
                 u_unfinished=self.unfinished, u_stalled=self.stalled, res_u_max=self.res_max_u, res_u_last=self.res_last["u"], res_s_last=self.res_last["s"])
        self.res_max_u = 0.0
        return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", default="data/reference/ct_xie/CT_mesh_julia.msh")
    ap.add_argument("--out", required=True)
    ap.add_argument("--solver", default="gkan", choices=["gkan", "nodal"])
    ap.add_argument("--jump", type=int, default=100)
    ap.add_argument("--n-total", type=int, default=60000)
    ap.add_argument("--stop-x", type=float, default=36.0)
    ap.add_argument("--max-blocks", type=int, default=0)
    ap.add_argument("--tol-u", type=float, default=3e-3)
    ap.add_argument("--tol-s", type=float, default=1e-4)
    ap.add_argument("--u-max-iter", type=int, default=3000)
    ap.add_argument("--s-max-iter", type=int, default=300)
    ap.add_argument("--nd-init", type=int, default=1500)
    ap.add_argument("--neurons", type=int, default=32)
    ap.add_argument("--mpnn", type=int, default=2)
    ap.add_argument("--degree", type=int, default=3)
    ap.add_argument("--net-dtype", default="float64")
    ap.add_argument("--s-dtype", default=None)
    ap.add_argument("--feat", default="polar")
    ap.add_argument("--res-mode", default="rel", choices=["rel", "rms"])
    ap.add_argument("--phase", default="snet", choices=["snet", "lbfgs", "direct"])
    ap.add_argument("--nsub", type=int, default=0)
    ap.add_argument("--newton", type=int, default=4)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--history", type=int, default=40)
    ap.add_argument("--max-backtrack", type=int, default=12)
    ap.add_argument("--rel-tol", type=float, default=1e-11)
    ap.add_argument("--stall-window", type=int, default=0)
    ap.add_argument("--stall-gain", type=float, default=0.95)
    ap.add_argument("--C", type=float, default=None)
    ap.add_argument("--gam", type=float, default=None)
    ap.add_argument("--no-kan", action="store_true", help="use Graph-MLP instead of GKAN for displacement/damage network")
    ap.add_argument("--snap-cycles", default="", help="comma-separated cycle numbers to save snap_N<cycle>.npz")
    ap.add_argument("--no-resume", action="store_true")
    a = ap.parse_args()
    par = {}
    if a.C is not None:
        par["C"] = a.C
    if a.gam is not None:
        par["gam"] = a.gam
    snap_cycles = [int(c) for c in a.snap_cycles.split(",") if c.strip()]
    m = CTDEM(a.mesh, jump=a.jump, par=par or None, solver=a.solver, neurons=a.neurons, mpnn=a.mpnn, degree=a.degree, net_dtype=a.net_dtype,
              tol_u=a.tol_u, tol_s=a.tol_s, u_max_iter=a.u_max_iter, s_max_iter=a.s_max_iter, history=a.history, phase=a.phase, feat=a.feat,
              res_mode=a.res_mode, nsub_fixed=a.nsub or None, newton=a.newton, stall_window=a.stall_window, stall_gain=a.stall_gain,
              compile=not a.no_compile, max_backtrack=a.max_backtrack, rel_tol=a.rel_tol, kan=not a.no_kan,
              s_dtype=a.s_dtype, nd_init=a.nd_init)
    print(f"solver {a.solver} phase {a.phase}, u_params {m.n_params}, s_params {m.n_params_s}, U0 {m.U0:.4f} mm, nodes {m.n}", flush=True)
    m.run(a.out, jump=a.jump, n_total=a.n_total, stop_x=a.stop_x, resume=not a.no_resume, log=lambda s: print(s, flush=True),
          max_blocks=a.max_blocks or None, snap_cycles=snap_cycles)


if __name__ == "__main__":
    main()

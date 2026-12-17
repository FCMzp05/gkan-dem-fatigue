from __future__ import annotations

import time
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
from nvmath.sparse.advanced import DirectSolver

from .core import ETA_P, E, F64, GC, HEIGHT, L0, UMAX, A0, Model, fatigue_f
from .fe_direct import FEDirect


def _csr_pattern(rows, cols, n, mask=None):

    if mask is None:
        mask = np.ones(len(rows), bool)
    key = rows[mask].astype(np.int64) * n + cols[mask]
    uniq, inv = np.unique(key, return_inverse=True)
    r = uniq // n
    indptr = np.searchsorted(r, np.arange(n + 1))
    return indptr, (uniq % n), inv, np.flatnonzero(mask)


class GpuSolver:


    def __init__(self, indptr, indices, n, dev):
        self.n, self.dev = n, dev
        self.K = torch.sparse_csr_tensor(torch.tensor(indptr, dtype=torch.int64, device=dev), torch.tensor(indices, dtype=torch.int64, device=dev),
                                         torch.ones(len(indices), dtype=F64, device=dev), size=(n, n))
        self.vals = self.K.values()
        self.b = torch.ones(n, dtype=F64, device=dev)
        self.s = DirectSolver(self.K, self.b)
        self.s.plan()
        self.s.factorize()
        self.s.solve()

    def solve(self, b):
        self.b.copy_(b)
        self.s.reset_operands(b=self.b)
        self.s.factorize()
        return self.s.solve().clone()


class FEGPU(FEDirect):
    def __init__(self, mesh_path, newton_tol=1e-9, newton_max=25, device="cuda"):
        self.dev = torch.device(device)
        self.M = M = Model(mesh_path, device=device)
        n, ne = M.n, M.ne
        self.newton_tol, self.newton_max = newton_tol, newton_max
        z = lambda *s: torch.zeros(*s, dtype=F64, device=self.dev)
        self.s = z(n)
        self.ep, self.ep33, self.eq = z(ne, 3), z(ne), z(ne)
        self.H, self.abar, self.aprev = z(ne), z(ne), z(ne)
        self.ux, self.uy = z(n), z(n)
        T = M.tri_np
        dofs = np.concatenate([2 * T[:, [0]], 2 * T[:, [0]] + 1, 2 * T[:, [1]], 2 * T[:, [1]] + 1, 2 * T[:, [2]], 2 * T[:, [2]] + 1], 1)
        self.dofs_np = dofs
        self.dofs_t = torch.tensor(dofs, dtype=torch.long, device=self.dev)
        self.B = torch.zeros(ne, 3, 6, dtype=F64, device=self.dev)
        for a in range(3):
            self.B[:, 0, 2 * a] = M.gx[:, a]
            self.B[:, 1, 2 * a + 1] = M.gy[:, a]
            self.B[:, 2, 2 * a] = M.gy[:, a]
            self.B[:, 2, 2 * a + 1] = M.gx[:, a]
        self.area = M.area
        self.Bt = self.B.transpose(1, 2).contiguous()
        self.tri = T
        self.tri_t = torch.tensor(T, dtype=torch.long, device=self.dev)
        self.evals = [0, 0]
        self.tm = dict(assemble=0.0, factor_solve=0.0, residual=0.0, s_solve=0.0)
        self.usolver = None
        sr, sc = np.repeat(T, 3, 1).ravel(), np.tile(T, (1, 3)).ravel()
        ip, ix, inv, _ = _csr_pattern(sr, sc, n)
        self.s_map = torch.tensor(inv, dtype=torch.long, device=self.dev)
        self.ssolver = GpuSolver(ip, ix, n, self.dev)
        self.setup_dofs()

    def setup_dofs(self):

        M, n = self.M, self.M.n
        fixed = torch.zeros(2 * n, dtype=torch.bool, device=self.dev)
        fixed[0::2] = M.mask_x == 0
        fixed[1::2] = M.mask_y == 0
        self.fixed_t = fixed
        free = torch.nonzero(~fixed).squeeze(1)
        self.free_t = free
        self.top_dofs = 2 * torch.tensor(M.top_np, dtype=torch.long, device=self.dev) + 1
        nf = len(free)
        fid = -np.ones(2 * n, np.int64)
        fid[free.cpu().numpy()] = np.arange(nf)
        rr = np.repeat(self.dofs_np, 6, 1).ravel()
        cc = np.tile(self.dofs_np, (1, 6)).ravel()
        fr, fc = fid[rr], fid[cc]
        valid = (fr >= 0) & (fc >= 0)
        ip, ix, inv, sel = _csr_pattern(fr, fc, nf, valid)
        self.u_map = torch.tensor(inv, dtype=torch.long, device=self.dev)
        self.u_sel = torch.tensor(sel, dtype=torch.long, device=self.dev)
        self.usolver = GpuSolver(ip, ix, nf, self.dev)
        self.scale = E * UMAX / HEIGHT * torch.repeat_interleave(M.h, 2)

    def _sync(self):
        torch.cuda.synchronize()
        return time.perf_counter()

    def solve_u(self, V, ux0, uy0):
        M = self.M
        g = M.g_mean(self.s)
        u = torch.stack([ux0, uy0], 1).reshape(-1).clone()
        u[self.top_dofs] = V * M.topw
        fx = self.fixed_t.clone()
        fx[self.top_dofs] = False
        u[fx] = 0.0
        free, nf = self.free_t, len(self.free_t)
        scale = self.scale[free]
        nit = 0

        def resid(uu):
            t0 = self._sync()
            eps = M.strain(uu[0::2], uu[1::2])
            ep, ep33, eq = M.return_map(eps, self.ep, self.ep33, self.eq, iters=30)
            sig = self.stress_inplane(eps, ep, ep33, g)
            R = torch.zeros(2 * M.n, dtype=F64, device=self.dev).index_add_(0, self.dofs_t.reshape(-1), (self.area[:, None] * torch.bmm(self.Bt, sig[:, :, None])[:, :, 0]).reshape(-1))
            r = float((R[free].abs() / scale).max())
            self.evals[0] += 1
            self.tm["residual"] += self._sync() - t0
            return eps, R, r

        eps, R, res = resid(u)
        for it in range(self.newton_max):
            self.R_last, self.last_res = R, res
            if res < self.newton_tol:
                break
            t0 = self._sync()
            D = self.tangent(eps, self.ep, self.ep33, self.eq, g)
            Ke = self.area[:, None, None] * torch.bmm(self.Bt, torch.bmm(D, self.B))
            v = self.usolver.vals
            v.zero_()
            v.index_add_(0, self.u_map, Ke.reshape(-1)[self.u_sel])
            t1 = self._sync()
            du = self.usolver.solve(-R[free])
            t2 = self._sync()
            self.tm["assemble"] += t1 - t0
            self.tm["factor_solve"] += t2 - t1
            alpha = 1.0
            while True:
                ut = u.clone()
                ut[free] += alpha * du
                et, Rt, rt = resid(ut)
                if rt < res or alpha < 1.0 / 512:
                    break
                alpha *= 0.5
            u, eps, R, res = ut, et, Rt, rt
            nit += 1
        else:
            self.R_last, self.last_res = R, res
        self.nit = nit
        return u[0::2].clone(), u[1::2].clone()

    def solve_s(self, P, f):
        M = self.M
        t0 = self._sync()
        K = (f * GC * L0)[:, None, None] * M.Kg + (2 * P + f * GC / L0)[:, None, None] * M.Me
        v = self.ssolver.vals
        v.zero_()
        v.index_add_(0, self.s_map, K.reshape(-1))
        rhs = torch.zeros(M.n, dtype=F64, device=self.dev).index_add_(0, self.tri_t.reshape(-1), torch.repeat_interleave(2 * P * M.area / 3, 3))
        x = self.ssolver.solve(rhs)
        self.tm["s_solve"] += self._sync() - t0
        return x

    def substep(self, V):
        M = self.M
        self.ux, self.uy = self.solve_u(V, self.ux, self.uy)
        eps = M.strain(self.ux, self.uy)
        ep, ep33, eq = M.return_map(eps, self.ep, self.ep33, self.eq, iters=30)
        self.ep, self.ep33, self.eq = ep, ep33, eq
        psi_e, psi_p = M.energies(eps, ep, ep33, eq)
        psi_tot = psi_e + ETA_P * psi_p
        self.H = torch.maximum(self.H, psi_tot)
        alpha = M.g_q0(self.s) * psi_tot
        self.abar = self.abar + (alpha - self.aprev).clamp_min(0.0)
        self.aprev = alpha
        s_new = self.solve_s(self.H, fatigue_f(self.abar))
        self.evals[1] += 1
        self.s = torch.clamp(torch.maximum(s_new, self.s), 0.0, 1.0)

    def tip(self):
        M = self.M
        s = self.s.cpu().numpy()
        x, y = M.nodes_np[:, 0], M.nodes_np[:, 1]
        m = (x > A0 - L0) & (np.abs(y - HEIGHT / 2) < 2 * L0) & (s > 0.5)
        return max(A0, float(x[m].max()) if m.any() else A0)


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cycles", type=int, default=800)
    ap.add_argument("--stop-da", type=float, default=0.41)
    a = ap.parse_args()
    fe = FEGPU(a.mesh)
    fe.run(a.out, cycles=a.cycles, stop_da=a.stop_da, log=lambda s: print(s, flush=True))
    from pathlib import Path
    (Path(a.out) / "phase_time.json").write_text(json.dumps(fe.tm, indent=1))

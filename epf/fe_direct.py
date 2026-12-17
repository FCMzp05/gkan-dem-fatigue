from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import torch
import os
_SOLVE = spl.spsolve
if os.environ.get('FE_SOLVER') == 'pardiso':
    from pypardiso import spsolve as _SOLVE

from .core import (A0, ALPHA_T, ETA_P, ETA_STAB, F64, G, GC, HEIGHT, HN, KBULK, L0, LAM, SY0, UMAX, E, Model, fatigue_f)


def HPRIME(eq):

    return HN * E * (1.0 + E / SY0 * eq) ** (HN - 1.0)


class FEDirect:
    def __init__(self, mesh_path, newton_tol=1e-9, newton_max=25):
        self.M = M = Model(mesh_path, device="cpu")
        n, ne = M.n, M.ne
        self.newton_tol, self.newton_max = newton_tol, newton_max
        z = lambda *s: torch.zeros(*s, dtype=F64)
        self.s = z(n)
        self.ep, self.ep33, self.eq = z(ne, 3), z(ne), z(ne)
        self.H, self.abar, self.aprev = z(ne), z(ne), z(ne)
        self.ux, self.uy = z(n), z(n)
        T = M.tri_np
        self.dofs = np.concatenate([2 * T[:, [0]], 2 * T[:, [0]] + 1, 2 * T[:, [1]], 2 * T[:, [1]] + 1, 2 * T[:, [2]], 2 * T[:, [2]] + 1], 1)
        gx, gy = M.gx.numpy(), M.gy.numpy()
        B = np.zeros((ne, 3, 6))
        for a in range(3):
            B[:, 0, 2 * a] = gx[:, a]
            B[:, 1, 2 * a + 1] = gy[:, a]
            B[:, 2, 2 * a] = gy[:, a]
            B[:, 2, 2 * a + 1] = gx[:, a]
        self.B = B
        self.area = M.area.numpy()
        self.fixed = np.zeros(2 * n, bool)
        self.fixed[2 * np.arange(n)] = M.mask_x.numpy() == 0
        self.fixed[2 * np.arange(n) + 1] = M.mask_y.numpy() == 0
        self.free = np.flatnonzero(~self.fixed)
        self.rr = np.repeat(self.dofs, 6, 1).ravel()
        self.cc = np.tile(self.dofs, (1, 6)).ravel()
        self.tri = T
        self.sr = np.repeat(T, 3, 1).ravel()
        self.sc = np.tile(T, (1, 3)).ravel()
        self.evals = [0, 0]
        self.tinfo = []

    def tangent(self, eps, ep0, ep330, eq0, g):

        ee11, ee22, ee12, ee33 = eps[:, 0] - ep0[:, 0], eps[:, 1] - ep0[:, 1], eps[:, 2] - ep0[:, 2], -ep330
        tr = ee11 + ee22 + ee33
        s11, s22, s33, s12 = 2 * G * (ee11 - tr / 3), 2 * G * (ee22 - tr / 3), 2 * G * (ee33 - tr / 3), 2 * G * ee12
        sn = torch.sqrt(s11 ** 2 + s22 ** 2 + s33 ** 2 + 2 * s12 ** 2)
        q = (1.5 ** 0.5) * sn
        ep, ep33, eq = self.M.return_map(eps, ep0, ep330, eq0, iters=30)
        dg = eq - eq0
        term = 1.0 + E / SY0 * eq
        Hp = HPRIME(eq)
        plastic = dg > 0
        th = torch.where(plastic, 1.0 - 3 * G * dg / q.clamp_min(1e-300), torch.ones_like(q))
        thb = torch.where(plastic, 3 * G / (3 * G + Hp) - 3 * G * dg / q.clamp_min(1e-300), torch.zeros_like(q))
        inv = 1.0 / sn.clamp_min(1e-300)
        n = torch.stack([s11 * inv, s22 * inv, s33 * inv, s12 * inv], 1)
        ne = eps.shape[0]
        D = torch.zeros(ne, 3, 3, dtype=F64, device=eps.device)
        K = KBULK
        dev_cols = [(2 / 3, -1 / 3, 0.0), (-1 / 3, 2 / 3, 0.0), (0.0, 0.0, 0.5)]
        for j in range(3):
            if j < 2:
                dn = n[:, j]
                trj = 1.0
            else:
                dn = n[:, 3]
                trj = 0.0
            for i, row in enumerate((0, 1, 3)):
                nrow = n[:, row]
                dv = dev_cols[j][i if i < 2 else 2] if True else 0.0
                val = K * trj * (1.0 if i < 2 else 0.0) + 2 * G * th * dv - 2 * G * thb * nrow * dn
                D[:, i, j] = val
        return g[:, None, None] * D

    def stress_inplane(self, eps, ep, ep33, g):
        M = self.M
        ee11, ee22, ee12, ee33 = eps[:, 0] - ep[:, 0], eps[:, 1] - ep[:, 1], eps[:, 2] - ep[:, 2], -ep33
        tr = ee11 + ee22 + ee33
        return g[:, None] * torch.stack([2 * G * ee11 + LAM * tr, 2 * G * ee22 + LAM * tr, 2 * G * ee12], 1)

    def solve_u(self, V, ux0, uy0):
        M = self.M
        g = M.g_mean(self.s)
        bc = np.zeros(M.n)
        bc[M.top_np] = V
        u = np.stack([ux0.numpy(), uy0.numpy()], 1).reshape(-1).copy()
        top_dofs = 2 * M.top_np + 1
        u[top_dofs] = V
        u[self.fixed & ~np.isin(np.arange(2 * M.n), top_dofs)] = 0.0
        nit = 0
        scale = E * UMAX / HEIGHT * np.repeat(M.h.numpy(), 2)

        def resid(uu):
            ux = torch.from_numpy(uu[0::2].copy())
            uy = torch.from_numpy(uu[1::2].copy())
            eps = M.strain(ux, uy)
            ep, ep33, eq = M.return_map(eps, self.ep, self.ep33, self.eq, iters=30)
            sig = self.stress_inplane(eps, ep, ep33, g).numpy()
            R = np.bincount(self.dofs.ravel(), weights=(self.area[:, None] * np.einsum("eji,ej->ei", self.B, sig)).ravel(), minlength=2 * M.n)
            self.evals[0] += 1
            return eps, R, float(np.max(np.abs(R[self.free]) / scale[self.free]))

        eps, R, res = resid(u)
        for it in range(self.newton_max):
            self.R_last, self.last_res = R, res
            if res < self.newton_tol:
                break
            D = self.tangent(eps, self.ep, self.ep33, self.eq, g).numpy()
            Ke = self.area[:, None, None] * np.einsum("eji,ejk,ekl->eil", self.B, D, self.B)
            Kg = sp.csr_matrix((Ke.ravel(), (self.rr, self.cc)), shape=(2 * M.n, 2 * M.n))
            Kff = Kg[self.free][:, self.free].tocsc()
            du = _SOLVE(Kff.tocsr(), -R[self.free])
            alpha = 1.0
            while True:
                ut = u.copy()
                ut[self.free] += alpha * du
                et, Rt, rt = resid(ut)
                if rt < res or alpha < 1.0 / 512:
                    break
                alpha *= 0.5
            u, eps, R, res = ut, et, Rt, rt
            nit += 1
        else:
            self.R_last, self.last_res = R, res
        self.nit = nit
        return u[0::2].copy(), u[1::2].copy()

    def solve_s(self, P, f):
        M = self.M
        K = (f * GC * L0)[:, None, None] * M.Kg + (2 * P + f * GC / L0)[:, None, None] * M.Me
        A = sp.csr_matrix((K.numpy().ravel(), (self.sr, self.sc)), shape=(M.n, M.n)).tocsc()
        rhs = np.bincount(self.tri.ravel(), weights=np.repeat((2 * P * M.area / 3).numpy(), 3), minlength=M.n)
        return torch.from_numpy(_SOLVE(A.tocsr(), rhs))

    def substep(self, V):
        M = self.M
        ux, uy = self.solve_u(V, self.ux, self.uy)
        self.ux, self.uy = torch.from_numpy(ux), torch.from_numpy(uy)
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
        s = self.s.numpy()
        x, y = M.nodes_np[:, 0], M.nodes_np[:, 1]
        m = (x > A0 - L0) & (np.abs(y - HEIGHT / 2) < 2 * L0) & (s > 0.5)
        return max(A0, float(x[m].max()) if m.any() else A0)

    def run(self, out, cycles=800, steps_per_cycle=20, stop_da=0.41, log=print, ckpt_every=25):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        half = steps_per_cycle // 2
        loads = np.concatenate([np.linspace(0.0, UMAX, half + 1), np.linspace(UMAX, 0.0, half + 1)[1:]])
        rows, start, ck = [], 0, out / "ckpt.pt"
        if ck.exists():
            st = torch.load(ck)
            for k in ("s", "ep", "ep33", "eq", "H", "abar", "aprev", "ux", "uy"):
                setattr(self, k, st[k])
            rows, start, self.evals = st["rows"], st["cycle"], st["evals"]
            log(f"resumed at {start}")
        wall0 = rows[-1]["wall_s"] if rows else 0.0
        t0 = time.perf_counter()
        for cyc in range(start + 1, cycles + 1):
            tc, e0 = time.perf_counter(), list(self.evals)
            nits = []
            for V in loads:
                self.substep(float(V))
                nits.append(self.nit)
            tip = self.tip()
            rows.append(dict(cycle=cyc, delta_a=tip - A0, alpha_bar_max=float(self.abar.max()), s_max=float(self.s.max()),
                             eq_max=float(self.eq.max()), newton_its=sum(nits), evals_u=self.evals[0] - e0[0],
                             cycle_wall_s=time.perf_counter() - tc, wall_s=wall0 + time.perf_counter() - t0))
            if cyc % 10 == 0 or cyc <= 3:
                r = rows[-1]
                log(f"FE N={cyc} da={r['delta_a']:.4f} abar={r['alpha_bar_max']:.3f} eq={r['eq_max']:.4f} newton={sum(nits)} wall={r['wall_s']:.0f}s", flush=True) if False else log(
                    f"FE N={cyc} da={r['delta_a']:.4f} abar={r['alpha_bar_max']:.3f} eq={r['eq_max']:.4f} newton={sum(nits)} wall={r['wall_s']:.0f}s")
            if cyc % ckpt_every == 0 or tip - A0 >= stop_da:
                with open(out / "results.csv", "w", newline="") as fh:
                    wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
                    wr.writeheader()
                    wr.writerows(rows)
                torch.save(dict(s=self.s, ep=self.ep, ep33=self.ep33, eq=self.eq, H=self.H, abar=self.abar, aprev=self.aprev,
                                ux=self.ux, uy=self.uy, rows=rows, cycle=cyc, evals=self.evals), ck)
            if tip - A0 >= stop_da:
                break
        (out / "summary.json").write_text(json.dumps(dict(cycles=rows[-1]["cycle"], delta_a=rows[-1]["delta_a"], wall_s=rows[-1]["wall_s"]), indent=1))
        return rows

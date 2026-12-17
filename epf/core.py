from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .optim import FusedLBFGS

E = 210_000.0
NU = 0.3
G = E / (2.0 * (1.0 + NU))
LAM = E * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))
KBULK = LAM + 2.0 * G / 3.0
SY0 = 440.0
HN = 0.1
L0 = 0.02
GC = 2.7
ALPHA_T = 11.25
ETA_STAB = 1.0e-6
ETA_P = 1.0
UMAX = 1.0e-3
A0 = 0.5
HEIGHT = 1.0
F64 = torch.float64


def load_mesh(path):
    import meshio

    mesh = meshio.read(str(path))
    nodes = np.asarray(mesh.points[:, :2], dtype=np.float64)
    tri = np.concatenate([np.asarray(c.data, dtype=np.int64) for c in mesh.cells if c.type == "triangle"])
    xy = nodes[tri]
    tw = (xy[:, 1, 0] - xy[:, 0, 0]) * (xy[:, 2, 1] - xy[:, 0, 1]) - (xy[:, 2, 0] - xy[:, 0, 0]) * (xy[:, 1, 1] - xy[:, 0, 1])
    flip = tw < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    bottom, top = set(), set()
    physical = mesh.cell_data.get("gmsh:physical")
    if physical is not None:
        for bi, block in enumerate(mesh.cells):
            if block.type != "line":
                continue
            for edge, tag in zip(block.data, physical[bi]):
                (bottom if int(tag) == 1 else top if int(tag) == 2 else set()).update(map(int, edge))
    if not bottom:
        bottom.update(np.flatnonzero(np.abs(nodes[:, 1]) < 1e-10).tolist())
    if not top:
        top.update(np.flatnonzero(np.abs(nodes[:, 1] - HEIGHT) < 1e-10).tolist())
    return nodes, tri, np.asarray(sorted(bottom)), np.asarray(sorted(top))


def plastic_energy(eq):

    return SY0 ** 2 / E * ((1.0 + E / SY0 * eq) ** (HN + 1.0) - 1.0) / (HN + 1.0)


def fatigue_f(abar):
    return torch.where(abar <= ALPHA_T, torch.ones_like(abar), (2.0 * ALPHA_T / (abar + ALPHA_T)) ** 2)


class Model:
    def __init__(self, mesh_path, device="cuda"):
        nodes, tri, bottom, top = load_mesh(mesh_path)
        self.dev = torch.device(device)
        x, y = nodes[:, 0], nodes[:, 1]
        i0, i1, i2 = tri.T
        area = 0.5 * ((x[i1] - x[i0]) * (y[i2] - y[i0]) - (x[i2] - x[i0]) * (y[i1] - y[i0]))
        gx = np.stack((y[i1] - y[i2], y[i2] - y[i0], y[i0] - y[i1]), 1) / (2 * area[:, None])
        gy = np.stack((x[i2] - x[i1], x[i0] - x[i2], x[i1] - x[i0]), 1) / (2 * area[:, None])
        T = lambda a, dt=F64: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=self.dev)
        self.n, self.ne = len(nodes), len(tri)
        self.nodes_np, self.tri_np, self.area_np = nodes, tri, area
        self.nodes, self.T = T(nodes), T(tri, torch.long)
        self.gx, self.gy, self.area = T(gx), T(gy), T(area)
        pat = np.array([[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]]) / 12.0
        self.Me = T(area[:, None, None] * pat[None])
        self.Kg = T(area[:, None, None] * (gx[:, :, None] * gx[:, None, :] + gy[:, :, None] * gy[:, None, :]))
        lumped = np.zeros(self.n)
        np.add.at(lumped, tri.ravel(), np.repeat(area / 3.0, 3))
        self.lumped = T(lumped)
        self.h = self.lumped.sqrt()
        mx = np.ones(self.n)
        my = np.ones(self.n)
        mx[bottom] = 0.0
        my[bottom] = 0.0
        my[top] = 0.0
        self.mask_x, self.mask_y = T(mx), T(my)
        self.top = T(top, torch.long)
        self.top_np = top
        self.topw = T(np.ones(len(top)))
        self.centers = nodes[tri].mean(1)
        self.q0w = T([2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0])

    def strain(self, ux, uy):
        a, b = ux[self.T], uy[self.T]
        return torch.stack([(a * self.gx).sum(1), (b * self.gy).sum(1), 0.5 * ((a * self.gy).sum(1) + (b * self.gx).sum(1))], 1)

    def g_mean(self, s):
        d = s[self.T].clamp(0.0, 1.0)
        m1 = d.mean(1)
        m2 = ((d * d).sum(1) + d[:, 0] * d[:, 1] + d[:, 1] * d[:, 2] + d[:, 2] * d[:, 0]) / 6.0
        return 1.0 - 2.0 * m1 + m2 + ETA_STAB

    def g_q0(self, s):
        d = s[self.T].clamp(0.0, 1.0)
        dq = (d * self.q0w).sum(1)
        return (1.0 - dq) ** 2 + ETA_STAB

    def return_map(self, eps, ep0, ep330, eq0, iters=8):

        ee11, ee22, ee12, ee33 = eps[:, 0] - ep0[:, 0], eps[:, 1] - ep0[:, 1], eps[:, 2] - ep0[:, 2], -ep330
        tr = ee11 + ee22 + ee33
        s11, s22, s33, s12 = 2 * G * ee11 + LAM * tr, 2 * G * ee22 + LAM * tr, 2 * G * ee33 + LAM * tr, 2 * G * ee12
        p = (s11 + s22 + s33) / 3.0
        d11, d22, d33, d12 = s11 - p, s22 - p, s33 - p, s12
        seq = torch.sqrt(1.5 * (d11 ** 2 + d22 ** 2 + d33 ** 2 + 2 * d12 ** 2))
        term0 = 1.0 + E / SY0 * eq0
        sy0 = SY0 * term0 ** HN
        phi = seq - sy0
        yielding = (phi > 0.0) & (seq >= 1e-10)
        gamma = phi.clamp_min(0.0) / (3 * G + HN * E * term0 ** (HN - 1.0))
        for _ in range(iters):
            term = 1.0 + E / SY0 * (eq0 + gamma)
            res = seq - 3 * G * gamma - SY0 * term ** HN
            der = -3 * G - HN * E * term ** (HN - 1.0)
            gamma = (gamma - res / der).clamp_min(0.0)
        gamma = torch.where(yielding, gamma, torch.zeros_like(gamma))
        inv = torch.where(seq > 1e-12, 1.0 / seq.clamp_min(1e-300), torch.zeros_like(seq))
        fac = 1.5 * gamma * inv
        ep = ep0 + torch.stack([fac * d11, fac * d22, fac * d12], 1)
        return ep, ep330 + fac * d33, eq0 + gamma

    def energies(self, eps, ep, ep33, eq):
        ee11, ee22, ee12, ee33 = eps[:, 0] - ep[:, 0], eps[:, 1] - ep[:, 1], eps[:, 2] - ep[:, 2], -ep33
        tr = ee11 + ee22 + ee33
        m = tr / 3.0
        dev2 = (ee11 - m) ** 2 + (ee22 - m) ** 2 + (ee33 - m) ** 2 + 2 * ee12 ** 2
        return 0.5 * KBULK * tr.clamp_min(0.0) ** 2 + G * dev2, plastic_energy(eq)

    def stress_eq(self, eps, ep, ep33):
        ee11, ee22, ee12, ee33 = eps[:, 0] - ep[:, 0], eps[:, 1] - ep[:, 1], eps[:, 2] - ep[:, 2], -ep33
        tr = ee11 + ee22 + ee33
        s11, s22, s33, s12 = 2 * G * ee11 + LAM * tr, 2 * G * ee22 + LAM * tr, 2 * G * ee33 + LAM * tr, 2 * G * ee12
        p = (s11 + s22 + s33) / 3.0
        return torch.sqrt(1.5 * ((s11 - p) ** 2 + (s22 - p) ** 2 + (s33 - p) ** 2 + 2 * s12 ** 2))

    def scatter_nodes(self, vals):
        return torch.zeros(self.n, dtype=vals.dtype, device=vals.device).index_add_(0, self.T.reshape(-1), vals.reshape(-1))

    def pot_u(self, ux, uy, g, ep0, ep330, eq0):

        eps = self.strain(ux, uy)
        with torch.no_grad():
            ep, ep33, eq = self.return_map(eps, ep0, ep330, eq0)
            dpsi = plastic_energy(eq) - plastic_energy(eq0)
        ee11, ee22, ee12, ee33 = eps[:, 0] - ep[:, 0], eps[:, 1] - ep[:, 1], eps[:, 2] - ep[:, 2], -ep33
        tr = ee11 + ee22 + ee33
        W = 0.5 * LAM * tr ** 2 + G * (ee11 ** 2 + ee22 ** 2 + ee33 ** 2 + 2 * ee12 ** 2)
        return (self.area * g * (W + dpsi)).sum()

    def pot_s(self, s, P, f):
        se = s[self.T]
        q1 = torch.einsum("ei,eij,ej->e", se, self.Kg, se)
        q2 = torch.einsum("ei,eij,ej->e", se, self.Me, se)
        lin = (2.0 * P * self.area / 3.0 * se.sum(1)).sum()
        return 0.5 * (f * GC * L0 * q1 + (2.0 * P + f * GC / L0) * q2).sum() - lin

    def s_diag(self, P, f):
        dk = torch.diagonal(self.Kg, dim1=1, dim2=2)
        dm = torch.diagonal(self.Me, dim1=1, dim2=2)
        loc = (f * GC * L0)[:, None] * dk + (2.0 * P + f * GC / L0)[:, None] * dm
        return self.scatter_nodes(loc)


class UField(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.z = torch.nn.Parameter(torch.zeros(n, 2, dtype=F64))

    def forward(self):
        return self.z


class SField(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.z = torch.nn.Parameter(torch.zeros(n, dtype=F64))


class EPF:
    def __init__(self, mesh_path, device="cuda", tol_u=1e-3, tol_s=1e-4, u_max_iter=400, s_max_iter=400,
                 check_every=10, history=20):
        self.M = M = Model(mesh_path, device)
        dev = M.dev
        n, ne = M.n, M.ne
        self.tol_u, self.tol_s, self.u_max_iter, self.s_max_iter, self.check_every = tol_u, tol_s, u_max_iter, s_max_iter, check_every
        z = lambda *s: torch.zeros(*s, dtype=F64, device=dev)
        self.s = z(n)
        self.ep, self.ep33, self.eq = z(ne, 3), z(ne), z(ne)
        self.H, self.abar, self.aprev = z(ne), z(ne), z(ne)
        self.u = z(n, 2)
        self.Vprev = 0.0
        self.zstore = {}
        self.zstore2 = {}
        self.multi_warm = False
        self.uf = UField(n).to(dev)
        self.Iu = dict(g=z(ne), ep=z(ne, 3), ep33=z(ne), eq=z(ne), bc=z(n), scale=z(()), pc=torch.ones(n, 1, dtype=F64, device=dev))
        self.jacobi = False
        self.uscale = HEIGHT ** 2 / (E * UMAX ** 2 * float(M.area.sum()))
        self.Iu["scale"].fill_(self.uscale)
        self.uopt = FusedLBFGS(self.uf, self._loss_u, self.Iu, history)
        self.sf = SField(n).to(dev)
        self.Is = dict(P=z(ne), f=z(ne), scale=z(()), pc=torch.ones(n, dtype=F64, device=dev))
        self.jacobi_s = False
        self.Is["scale"].fill_(1.0 / (GC * HEIGHT))
        self.sopt = FusedLBFGS(self.sf, self._loss_s, self.Is, history)
        self.evals = [0, 0]
        self.iters = [0, 0]
        self.first = {"u": True, "s": True}
        self.res_u_last = float("nan")
        self.res_s_last = float("nan")

    def _loss_u(self, I):
        M = self.M
        z = self.uf.z * I["pc"]
        ux = UMAX * z[:, 0] * M.mask_x
        uy = I["bc"] + UMAX * z[:, 1] * M.mask_y
        return M.pot_u(ux, uy, I["g"], I["ep"], I["ep33"], I["eq"]) * I["scale"]

    def _loss_s(self, I):
        return self.M.pot_s(self.sf.z * I["pc"], I["P"], I["f"]) * I["scale"]

    def fields(self):
        M = self.M
        z = self.uf.z.detach() * self.Iu["pc"]
        return UMAX * z[:, 0] * M.mask_x, self.Iu["bc"] + UMAX * z[:, 1] * M.mask_y

    def zu(self):

        return (self.uopt.theta.view(-1, 2) * self.Iu["pc"]).reshape(-1).clone()

    def set_pc(self):
        M = self.M
        if not self.jacobi:
            self.Iu["pc"].fill_(1.0)
            return
        if not hasattr(self, "_d1"):
            self._d1 = M.scatter_nodes(M.area[:, None] * (M.gx ** 2 + M.gy ** 2))
        g = M.g_mean(self.s)
        d = M.scatter_nodes(g[:, None] * M.area[:, None] * (M.gx ** 2 + M.gy ** 2))
        self.Iu["pc"].copy_(torch.sqrt(self._d1 / d).clamp(max=1000.0)[:, None])

    def _init_lin(self):
        M, dev = self.M, self.M.dev
        z = lambda *s: torch.zeros(*s, dtype=F64, device=dev)
        self.lf = UField(M.n).to(dev)
        self.Il = dict(g=z(M.ne), ep=z(M.ne, 3), ep33=z(M.ne), bc=z(M.n))
        self.lopt = FusedLBFGS(self.lf, self._loss_lin, self.Il, 20)

    def _loss_lin(self, I):
        M = self.M
        z = self.lf.z
        ux = UMAX * z[:, 0] * M.mask_x
        uy = I["bc"] + UMAX * z[:, 1] * M.mask_y
        eps = M.strain(ux, uy)
        e11, e22, e12, e33 = eps[:, 0] - I["ep"][:, 0], eps[:, 1] - I["ep"][:, 1], eps[:, 2] - I["ep"][:, 2], -I["ep33"]
        tr = e11 + e22 + e33
        W = 0.5 * LAM * tr ** 2 + G * (e11 ** 2 + e22 ** 2 + e33 ** 2 + 2 * e12 ** 2)
        return (M.area * I["g"] * W).sum() * self.uscale

    def solve_picard(self, V, guess, tol_lin=1e-6, picard_tol=1e-4, picard_max=10, nsub=1):

        if not hasattr(self, "lf"):
            self._init_lin()
        M, I = self.M, self.Il
        bc = torch.zeros(M.n, dtype=F64, device=M.dev)
        bc[M.top] = V * M.topw
        I["bc"].copy_(bc)
        I["g"].copy_(M.g_mean(self.s))
        ep_start, ep33_start, eq_start = self.ep.clone(), self.ep33.clone(), self.eq.clone()
        epw, ep33w, eqw = ep_start.clone(), ep33_start.clone(), eq_start.clone()
        old_u = self.u.clone()
        self.lopt.theta.copy_(self.uopt.theta if guess is None else guess.reshape(-1))
        self.lopt.theta.copy_(self.uopt.theta if guess is None else guess.reshape(-1))
        npic = 0
        for sub in range(nsub):
            if sub > 0:
                ep_start, ep33_start, eq_start = epw.clone(), ep33w.clone(), eqw.clone()
            for _pic in range(picard_max):
                npic += 1
                I["ep"].copy_(epw)
                I["ep33"].copy_(ep33w)
                done = [False]
                calls = [0]

                def check():
                    calls[0] += 1
                    if calls[0] == 1:
                        self.lopt.evaluate()
                    g = self.lopt.g.view(M.n, 2).abs().amax(1)
                    done[0] = float((g / (self.uscale * UMAX * E * UMAX / HEIGHT * M.h)).max()) < tol_lin
                    return done[0]
                it, ne, _f = self.lopt.run(20000, 0.0, keep_history=True, check=check, check_every=10, check_first=True)
                self.evals[0] += max(ne, 1)
                self.iters[0] += it
                z = self.lf.z.detach()
                ux, uy = UMAX * z[:, 0] * M.mask_x, I["bc"] + UMAX * z[:, 1] * M.mask_y
                u_new = torch.stack([ux, uy], 1)
                with torch.no_grad():
                    epw, ep33w, eqw = M.return_map(M.strain(ux, uy), ep_start, ep33_start, eq_start, iters=30)
                change = float(torch.linalg.norm((u_new - old_u).reshape(-1)) / (torch.linalg.norm(u_new.reshape(-1)) + 1e-10))
                old_u = u_new
                if change < picard_tol:
                    break
        self.npicard = npic
        self.uopt.theta.copy_(self.lopt.theta)
        self.Iu["bc"].copy_(bc)
        return True

    def _res_u(self):
        g = (self.uopt.g.view(self.M.n, 2) / self.Iu["pc"]).abs().amax(1)
        return float((g / (self.uscale * UMAX * E * UMAX / HEIGHT * self.M.h)).max())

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
        if guess is None:
            guess = (self.uopt.theta.view(-1, 2) * I["pc"]).reshape(-1).clone()
        self.set_pc()
        self.uopt.theta.copy_((guess.view(-1, 2) / I["pc"]).reshape(-1))
        done = [False]
        calls = [0]

        def check():
            calls[0] += 1
            if calls[0] == 1:
                self.uopt.evaluate()
            r = self._res_u()
            self.res_u_last = r
            done[0] = r < tol
            return done[0]
        budget = max_iter if not self.first["u"] else max(max_iter, 4000)
        self.first["u"] = False
        it, ne, _ = self.uopt.run(budget, 0.0, keep_history=True, check=check, check_every=self.check_every, check_first=True)
        self.evals[0] += max(ne, 1)
        self.iters[0] += it
        if not done[0]:
            check()
        return done[0]

    def solve_s(self, P, f, tol=None, max_iter=None):
        M, I = self.M, self.Is
        tol = self.tol_s if tol is None else tol
        max_iter = self.s_max_iter if max_iter is None else max_iter
        I["P"].copy_(P)
        I["f"].copy_(f)
        diag = M.s_diag(P, f)
        if self.jacobi_s:
            I["pc"].copy_(torch.sqrt(diag.median() / diag))
        else:
            I["pc"].fill_(1.0)
        self.sopt.theta.copy_(self.s / I["pc"])
        done = [False]
        calls = [0]

        def check():
            calls[0] += 1
            if calls[0] == 1:
                self.sopt.evaluate()
            r = float((self.sopt.g.abs() / (self.Is["pc"] * self.Is["scale"] * diag)).max())
            self.res_s_last = r
            done[0] = r < tol
            return done[0]
        budget = max_iter if not self.first["s"] else max(max_iter, 4000)
        self.first["s"] = False
        it, ne, _ = self.sopt.run(budget, 0.0, keep_history=True, check=check, check_every=self.check_every, check_first=True)
        self.evals[1] += max(ne, 1)
        self.iters[1] += it
        if not done[0]:
            check()
        return self.sopt.theta * I["pc"]

    def substep(self, V, guess=None):
        M = self.M
        ok = self.solve_picard(V, guess, nsub=getattr(self, "nsub", 1)) if getattr(self, "mode", "dem") == "picard" else self.solve_u(V, guess)
        ux, uy = self.fields()
        eps = M.strain(ux, uy)
        with torch.no_grad():
            self.u.copy_(torch.stack([ux, uy], 1))
            ep, ep33, eq = M.return_map(eps, self.ep, self.ep33, self.eq)
            self.ep.copy_(ep)
            self.ep33.copy_(ep33)
            self.eq.copy_(eq)
            psi_e, psi_p = M.energies(eps, self.ep, self.ep33, self.eq)
            psi_tot = psi_e + ETA_P * psi_p
            self.H.copy_(torch.maximum(self.H, psi_tot))
            alpha = M.g_q0(self.s) * psi_tot
            self.abar.add_((alpha - self.aprev).clamp_min(0.0))
            self.aprev.copy_(alpha)
            f = fatigue_f(self.abar)
        s_new = self.solve_s(self.H, f)
        with torch.no_grad():
            self.s.copy_(torch.clamp(torch.maximum(s_new, self.s), 0.0, 1.0))
        return ok

    def tip(self):
        M = self.M
        s = self.s.cpu().numpy()
        x, y = M.nodes_np[:, 0], M.nodes_np[:, 1]
        m = (x > A0 - L0) & (np.abs(y - HEIGHT / 2) < 2 * L0) & (s > 0.5)
        return max(A0, float(x[m].max()) if m.any() else A0)

    def run(self, out, cycles=800, steps_per_cycle=20, stop_da=0.41, ckpt_every=25, resume=True, log=print):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        half = steps_per_cycle // 2
        loads = np.concatenate([np.linspace(0.0, UMAX, half + 1), np.linspace(UMAX, 0.0, half + 1)[1:]])
        rows = []
        start = 0
        ck = out / "ckpt.pt"
        if resume and ck.exists():
            st = torch.load(ck, map_location=self.M.dev)
            for k in ("s", "ep", "ep33", "eq", "H", "abar", "aprev", "u"):
                getattr(self, k).copy_(st[k])
            self.uopt.theta.copy_(st["theta"])
            if "theta_s" in st and getattr(self, "snet", False):
                self.sopt.theta.copy_(st["theta_s"])
            if "D_eq" in st and hasattr(self, "_D_eq"):
                self._D_eq, self._D_a = float(st["D_eq"]), float(st["D_a"])
            self.zstore = st["zstore"]
            self.zstore2 = st.get("zstore2", {})
            self.Vprev = st["Vprev"]
            if hasattr(self, "_z_cur"):
                self._z_cur.copy_(self.u / UMAX)
                self._z_ready = True
            self.first = {"u": False, "s": bool(getattr(self, "snet", False) and "theta_s" not in st)}
            rows = st["rows"]
            start = st["cycle"]
            self.evals, self.iters = st["evals"], st["iters"]
            log(f"resumed at cycle {start}")
        t0 = time.perf_counter()
        wall0 = rows[-1]["wall_s"] if rows else 0.0
        for cyc in range(start + 1, cycles + 1):
            e0, i0, tc = list(self.evals), list(self.iters), time.perf_counter()
            fails = 0
            for k, V in enumerate(loads):
                if k in self.zstore:
                    if self.multi_warm and k in self.zstore2:
                        guess = [self.zstore[k], 2.0 * self.zstore[k] - self.zstore2[k]]
                    else:
                        guess = self.zstore[k]
                elif self.Vprev > 0.0:
                    guess = self.zu() * (V / self.Vprev) if V > 0 else self.zu()
                else:
                    guess = None
                ok = self.substep(float(V), guess)
                fails += 0 if ok else 1
                if k in self.zstore:
                    self.zstore2[k] = self.zstore[k]
                self.zstore[k] = self.zu()
                self.Vprev = float(V)
            tip = self.tip()
            row = dict(cycle=cyc, delta_a=tip - A0, alpha_bar_max=float(self.abar.max()), s_max=float(self.s.max()),
                       eq_max=float(self.eq.max()), evals_u=self.evals[0] - e0[0], evals_s=self.evals[1] - e0[1],
                       iters_u=self.iters[0] - i0[0], iters_s=self.iters[1] - i0[1], u_fail=fails, res_u=self.res_u_last,
                       res_s=self.res_s_last, cycle_wall_s=time.perf_counter() - tc, wall_s=wall0 + time.perf_counter() - t0)
            rows.append(row)
            if cyc % 10 == 0 or cyc <= 3:
                log(f"N={cyc} da={row['delta_a']:.4f} abar={row['alpha_bar_max']:.3f} eq={row['eq_max']:.4f} "
                    f"evals u/s={row['evals_u']}/{row['evals_s']} fail={fails} wall={row['wall_s']:.0f}s")
            if cyc % ckpt_every == 0 or tip - A0 >= stop_da:
                with open(out / "results.csv", "w", newline="") as fh:
                    wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
                    wr.writeheader()
                    wr.writerows(rows)
                ck_d = dict(s=self.s, ep=self.ep, ep33=self.ep33, eq=self.eq, H=self.H, abar=self.abar, aprev=self.aprev,
                            u=self.u, theta=self.uopt.theta.clone(), zstore=self.zstore, zstore2=self.zstore2, Vprev=self.Vprev, rows=rows,
                            cycle=cyc, evals=self.evals, iters=self.iters)
                if getattr(self, "snet", False):
                    ck_d["theta_s"] = self.sopt.theta.clone()
                if hasattr(self, "_D_eq"):
                    ck_d["D_eq"], ck_d["D_a"] = self._D_eq, self._D_a
                torch.save(ck_d, ck)
            if tip - A0 >= stop_da:
                break
        np.savez_compressed(out / "final_state.npz", s=self.s.cpu().numpy(), ep=self.ep.cpu().numpy(), eq=self.eq.cpu().numpy(),
                            abar=self.abar.cpu().numpy(), H=self.H.cpu().numpy(), nodes=self.M.nodes_np, tris=self.M.tri_np)
        summary = dict(cycles=rows[-1]["cycle"], delta_a=rows[-1]["delta_a"], wall_s=rows[-1]["wall_s"],
                       evals_u=self.evals[0], evals_s=self.evals[1], tol_u=self.tol_u, tol_s=self.tol_s)
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        return rows, summary

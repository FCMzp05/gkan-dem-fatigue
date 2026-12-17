from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import meshio
import numpy as np
import scipy.sparse as sp

try:
    from pypardiso import PyPardisoSolver
    _HAVE_PARDISO = True
except Exception:
    _HAVE_PARDISO = False
    import scipy.sparse.linalg as spl

P = dict(E=161000.0, nu=0.3, sy0=900.0, Qinf=80.0, b=5.0, C=12000.0, gam=80.0,
         l0=0.4, GcI=47.5, GcII=47.5, eta_stab=1e-4, aT=5000.0,
         F3D=25000.0, thick=25.0, R=0.1, steps=20, pin_r=5.0,
         pin_up=(8.0, 35.0), pin_lo=(8.0, 13.0), tip=(14.0, 24.0), W=50.0, stop_x=36.0)


class Solver:
    def __init__(self):
        self.ps = PyPardisoSolver() if _HAVE_PARDISO else None
        self.A = None

    def factor(self, A):
        A = A.tocsr()
        self.A = A
        if self.ps is not None:
            self.ps.factorize(A)
        else:
            self.lu = spl.splu(A.tocsc())

    def solve(self, b):
        if self.ps is not None:
            return self.ps.solve(self.A, b)
        return self.lu.solve(b)


def spsolve(A, b):
    if _HAVE_PARDISO:
        from pypardiso import spsolve as _s
        return _s(A.tocsr(), b)
    return spl.spsolve(A.tocsc(), b)


class CTXie:
    def __init__(self, mesh_path, jump=100, par=None):
        self.p = dict(P)
        if par:
            self.p.update(par)
        p = self.p
        self.E, self.nu = p["E"], p["nu"]
        self.G = self.E / (2 * (1 + self.nu))
        self.lam = self.E * self.nu / ((1 + self.nu) * (1 - 2 * self.nu))
        self.jump = jump
        m = meshio.read(str(mesh_path))
        pts = m.points[:, :2]
        tri = np.concatenate([c.data for c in m.cells if c.type == "triangle"]).astype(np.int64)
        used = np.unique(tri)
        rm = -np.ones(len(pts), np.int64)
        rm[used] = np.arange(len(used))
        self.X, self.T = pts[used], rm[tri]
        self.n, self.ne = len(self.X), len(self.T)
        X, T = self.X, self.T
        xy = X[T]
        tw = (xy[:, 1, 0] - xy[:, 0, 0]) * (xy[:, 2, 1] - xy[:, 0, 1]) - (xy[:, 2, 0] - xy[:, 0, 0]) * (xy[:, 1, 1] - xy[:, 0, 1])
        flip = tw < 0
        self.T[flip] = self.T[flip][:, [0, 2, 1]]
        T = self.T
        xy = X[T]
        bb = np.stack([xy[:, 1, 1] - xy[:, 2, 1], xy[:, 2, 1] - xy[:, 0, 1], xy[:, 0, 1] - xy[:, 1, 1]], 1)
        cc = np.stack([xy[:, 2, 0] - xy[:, 1, 0], xy[:, 0, 0] - xy[:, 2, 0], xy[:, 1, 0] - xy[:, 0, 0]], 1)
        self.A = 0.5 * np.abs(bb[:, 0] * cc[:, 1] - bb[:, 1] * cc[:, 0])
        self.gx, self.gy = bb / (2 * self.A[:, None]), cc / (2 * self.A[:, None])
        B = np.zeros((self.ne, 3, 6))
        B[:, 0, 0::2] = self.gx
        B[:, 1, 1::2] = self.gy
        B[:, 2, 0::2] = self.gy
        B[:, 2, 1::2] = self.gx
        self.B = B
        lam, G = self.lam, self.G
        D = np.array([[lam + 2 * G, lam, 0.0], [lam, lam + 2 * G, 0.0], [0.0, 0.0, G]])
        self.D = D
        self.Ke0 = np.einsum("eji,jk,ekl,e->eil", B, D, B, self.A)
        self.dof = np.stack([2 * T[:, 0], 2 * T[:, 0] + 1, 2 * T[:, 1], 2 * T[:, 1] + 1, 2 * T[:, 2], 2 * T[:, 2] + 1], 1)
        self.Kg0 = (self.A[:, None, None] * (self.gx[:, :, None] * self.gx[:, None, :] + self.gy[:, :, None] * self.gy[:, None, :]))
        self.Me0 = self.A[:, None, None] / 12.0 * (np.ones((3, 3)) + np.eye(3))[None]
        ed = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
        key = np.sort(ed, 1)
        _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        bnd = ed[cnt[inv.ravel()] == 1]
        mid = X[bnd].mean(1)
        r = p["pin_r"]

        def on_circle(c):
            d1 = np.hypot(X[bnd[:, 0], 0] - c[0], X[bnd[:, 0], 1] - c[1])
            d2 = np.hypot(X[bnd[:, 1], 0] - c[0], X[bnd[:, 1], 1] - c[1])
            return (np.abs(d1 - r) < 1e-6) & (np.abs(d2 - r) < 1e-6)

        up, lo = on_circle(p["pin_up"]), on_circle(p["pin_lo"])
        self.edges_up, self.edges_lo = bnd[up], bnd[lo]
        assert len(self.edges_up) > 8 and len(self.edges_lo) > 8, (len(self.edges_up), len(self.edges_lo))
        self.fix_node = int(np.argmin(np.hypot(X[:, 0] - p["W"], X[:, 1] - 0.0)))
        self.unit_load = np.zeros(2 * self.n)
        for edges, sgn in ((self.edges_up, 1.0), (self.edges_lo, -1.0)):
            L = np.hypot(*(X[edges[:, 1]] - X[edges[:, 0]]).T)
            np.add.at(self.unit_load, 2 * edges[:, 0] + 1, sgn * 0.5 * L)
            np.add.at(self.unit_load, 2 * edges[:, 1] + 1, sgn * 0.5 * L)
        fixed = np.zeros(2 * self.n, bool)
        fixed[2 * self.fix_node] = fixed[2 * self.fix_node + 1] = True
        self.free = np.flatnonzero(~fixed)
        fid = -np.ones(2 * self.n, np.int64)
        fid[self.free] = np.arange(len(self.free))
        self.fid = fid
        c = np.zeros(2 * self.n)
        c[0::2] = -(X[:, 1] - X[self.fix_node, 1])
        c[1::2] = X[:, 0] - X[self.fix_node, 0]
        self.c_free = c[self.free] / np.linalg.norm(c[self.free])
        z = lambda *s: np.zeros(s)
        self.s = z(self.n)
        self.ep, self.ep33, self.peq = z(self.ne, 3), z(self.ne), z(self.ne)
        self.al, self.al33 = z(self.ne, 3), z(self.ne)
        self.HI, self.HII, self.abar, self.psid_prev = z(self.ne), z(self.ne), z(self.ne), z(self.ne)
        self.u = z(2 * self.n)
        self.solver = Solver()
        self.L_contact = np.pi * p["pin_r"]
        self.tm = dict(factor=0.0, solve=0.0, rmap=0.0, phase=0.0)
        self.nsolve = 0
        self.npicard = 0

    def s_qp(self, s=None):
        s = self.s if s is None else s
        sn = s[self.T]
        return sn.sum(1, keepdims=True) / 6.0 + 0.5 * sn

    def g_el(self):
        sq = np.clip(self.s_qp(), 0.0, 1.0)
        return ((1.0 - sq) ** 2 + self.p["eta_stab"]).mean(1)

    def sigY(self, p):
        return self.p["sy0"] + self.p["Qinf"] * (1.0 - np.exp(-self.p["b"] * p))

    def dsigY(self, p):
        return self.p["Qinf"] * self.p["b"] * np.exp(-self.p["b"] * p)

    def plastic_energy(self, p):
        Q, b, sy0 = self.p["Qinf"], self.p["b"], self.p["sy0"]
        out = sy0 * p + Q * (p + (np.exp(-b * p) - 1.0) / b)
        return np.where(np.abs(p) < 1e-12, 0.0, out)

    def return_map(self, eps, ep, ep33, peq, al, al33):

        G, lam, C, gam = self.G, self.lam, self.p["C"], self.p["gam"]
        ee11, ee22, ee12, ee33 = eps[:, 0] - ep[:, 0], eps[:, 1] - ep[:, 1], eps[:, 2] - ep[:, 2], -ep33
        tr = ee11 + ee22 + ee33
        s11, s22, s33, s12 = 2 * G * ee11 + lam * tr, 2 * G * ee22 + lam * tr, 2 * G * ee33 + lam * tr, 2 * G * ee12
        pm = (s11 + s22 + s33) / 3.0
        s11, s22, s33 = s11 - pm, s22 - pm, s33 - pm
        x11, x22, x12, x33 = s11 - al[:, 0], s22 - al[:, 1], s12 - al[:, 2], s33 - al33
        xeq = np.sqrt(np.maximum(0.0, 1.5 * (x11 ** 2 + x22 ** 2 + x33 ** 2 + 2 * x12 ** 2)))
        inv = np.where(xeq > 1e-12, 1.0 / np.maximum(xeq, 1e-300), 0.0)
        n11, n22, n33, n12 = 1.5 * x11 * inv, 1.5 * x22 * inv, 1.5 * x33 * inv, 1.5 * x12 * inv
        ftr = xeq - self.sigY(peq)
        act = (ftr > 0.0) & (xeq >= 1e-12)
        ep, ep33, peq, al, al33 = ep.copy(), ep33.copy(), peq.copy(), al.copy(), al33.copy()
        if not act.any():
            return ep, ep33, peq, al, al33
        ia = np.flatnonzero(act)
        a11, a22, a12, a33 = al[ia, 0], al[ia, 1], al[ia, 2], al33[ia]
        S11, S22, S33, S12 = s11[ia], s22[ia], s33[ia], s12[ia]
        N11, N22, N33, N12 = n11[ia], n22[ia], n33[ia], n12[ia]
        p0 = peq[ia]
        kin = 2.0 / 3.0 * C

        def ev(D):
            dg = 1.0 + gam * D
            A11, A22, A33, A12 = (a11 + kin * N11 * D) / dg, (a22 + kin * N22 * D) / dg, (a33 + kin * N33 * D) / dg, (a12 + kin * N12 * D) / dg
            X11, X22, X33, X12 = S11 - 2 * G * D * N11 - A11, S22 - 2 * G * D * N22 - A22, S33 - 2 * G * D * N33 - A33, S12 - 2 * G * D * N12 - A12
            xe = np.sqrt(np.maximum(0.0, 1.5 * (X11 ** 2 + X22 ** 2 + X33 ** 2 + 2 * X12 ** 2)))
            gval = xe - self.sigY(p0 + D)
            d11, d22, d33, d12 = [(kin * nn - gam * aa) / dg ** 2 for nn, aa in ((N11, a11), (N22, a22), (N33, a33), (N12, a12))]
            dX11, dX22, dX33, dX12 = -2 * G * N11 - d11, -2 * G * N22 - d22, -2 * G * N33 - d33, -2 * G * N12 - d12
            xdx = X11 * dX11 + X22 * dX22 + X33 * dX33 + 2 * X12 * dX12
            dxe = np.where(xe > 1e-18, 1.5 * xdx / np.maximum(xe, 1e-300), 0.0)
            dgv = dxe - self.dsigY(p0 + D)
            gval = np.where(xe < 1e-18, -self.sigY(p0 + D), gval)
            dgv = np.where(xe < 1e-18, 0.0, dgv)
            return gval, dgv

        D0 = np.maximum(ftr[ia] / np.maximum(3 * G + C + self.dsigY(p0), 1e-12), 0.0)
        lo = np.zeros_like(D0)
        hi = np.maximum(2 * D0, 1e-12)
        for _ in range(30):
            gh, _ = ev(hi)
            bad = gh > 0
            if not bad.any():
                break
            hi = np.where(bad, hi * 2, hi)
        D = D0.copy()
        tol = 1e-10 * (xeq[ia] + self.p["sy0"])
        done = np.zeros(len(ia), bool)
        for _ in range(200):
            gv, dgv = ev(D)
            done |= np.abs(gv) < tol
            if done.all():
                break
            lo = np.where(~done & (gv > 0), D, lo)
            hi = np.where(~done & (gv <= 0), D, hi)
            Dn = np.where(np.abs(dgv) < 1e-30, 0.5 * (lo + hi), D - gv / np.where(dgv == 0, 1, dgv))
            Dn = np.clip(Dn, lo + 1e-14, hi - 1e-14)
            D = np.where(done, D, Dn)
        dg = 1.0 + gam * D
        ep[ia, 0] += D * N11
        ep[ia, 1] += D * N22
        ep[ia, 2] += D * N12
        ep33[ia] += D * N33
        peq[ia] = p0 + D
        al[ia, 0], al[ia, 1], al[ia, 2], al33[ia] = (a11 + kin * N11 * D) / dg, (a22 + kin * N22 * D) / dg, (a12 + kin * N12 * D) / dg, (a33 + kin * N33 * D) / dg
        return ep, ep33, peq, al, al33

    def assemble_K(self):
        gel = self.g_el()
        vals = (gel[:, None, None] * self.Ke0).reshape(-1)
        K = sp.csr_matrix((vals, (np.repeat(self.dof, 6, 1).ravel(), np.tile(self.dof, (1, 6)).ravel())), shape=(2 * self.n, 2 * self.n))
        return K, gel

    def factor_u(self):
        t0 = time.perf_counter()
        K, gel = self.assemble_K()
        self.gel = gel
        Kf = K[self.free][:, self.free]
        nf = len(self.free)
        cc = sp.csr_matrix(self.c_free.reshape(-1, 1))
        Kb = sp.bmat([[Kf, cc], [cc.T, None]], format="csr")
        self.nf = nf
        self.solver.factor(Kb)
        self.tm["factor"] += time.perf_counter() - t0

    def strain(self, u):
        ue = u[self.dof]
        eps = np.einsum("eij,ej->ei", self.B, ue)
        eps[:, 2] *= 0.5
        return eps

    def solve_u(self, tline, ep, ep33):
        sig_p = np.stack([self.lam * ep33 + (self.lam + 2 * self.G) * ep[:, 0] + self.lam * ep[:, 1],
                          self.lam * ep33 + self.lam * ep[:, 0] + (self.lam + 2 * self.G) * ep[:, 1],
                          2 * self.G * ep[:, 2]], 1)
        fe = self.A[:, None] * np.einsum("eji,ej->ei", self.B, sig_p) * self.gel[:, None]
        rhs = np.zeros(2 * self.n)
        np.add.at(rhs, self.dof.ravel(), fe.ravel())
        rhs += tline * self.unit_load
        t0 = time.perf_counter()
        b = np.concatenate([rhs[self.free], [0.0]])
        x = self.solver.solve(b)
        self.tm["solve"] += time.perf_counter() - t0
        self.nsolve += 1
        u = np.zeros(2 * self.n)
        u[self.free] = x[:self.nf]
        return u

    def substep_load(self, t_prev, t_val):

        dt = t_val - t_prev
        nsub = max(1, int(np.ceil(abs(dt) / 50.0)))
        ep, ep33, peq, al, al33 = self.ep, self.ep33, self.peq, self.al, self.al33
        u = self.u
        self.factor_u()
        for k in range(1, nsub + 1):
            tcur = t_prev + dt * k / nsub
            tline = tcur / self.L_contact
            st0 = (ep.copy(), ep33.copy(), peq.copy(), al.copy(), al33.copy())
            work = st0
            for _ in range(10):
                uold = u[self.free].copy()
                u = self.solve_u(tline, work[0], work[1])
                t0 = time.perf_counter()
                work = self.return_map(self.strain(u), *st0)
                self.tm["rmap"] += time.perf_counter() - t0
                self.npicard += 1
                nn = np.linalg.norm(u[self.free])
                if np.linalg.norm(u[self.free] - uold) / (nn + 1e-10) < 1e-3:
                    break
            ep, ep33, peq, al, al33 = work
        self.ep, self.ep33, self.peq, self.al, self.al33 = ep, ep33, peq, al, al33
        self.u = u

    def energies(self):
        eps = self.strain(self.u)
        ee11, ee22, ee12 = eps[:, 0] - self.ep[:, 0], eps[:, 1] - self.ep[:, 1], eps[:, 2] - self.ep[:, 2]
        tr = ee11 + ee22
        det = ee11 * ee22 - ee12 ** 2
        disc = np.sqrt(np.maximum(0.0, (tr / 2) ** 2 - det))
        e1, e2 = tr / 2 + disc, tr / 2 - disc
        e1p, e2p, trp = np.maximum(e1, 0), np.maximum(e2, 0), np.maximum(e1 + e2, 0)
        psiI = 0.5 * self.lam * trp ** 2
        psiII = self.G * (e1p ** 2 + e2p ** 2)
        return psiI, psiII, psiI + psiII

    def fdeg(self, abar):
        aT = self.p["aT"]
        return (aT / (abar + aT + 1e-12)) ** 2

    def solve_phase(self):
        t0 = time.perf_counter()
        p = self.p
        f = self.fdeg(self.abar)
        D = self.HI / p["GcI"] + self.HII / p["GcII"] + self.plastic_energy(self.peq) / p["GcII"]
        Ke = (f * p["l0"])[:, None, None] * self.Kg0 + (f / p["l0"] + 2.0 * D)[:, None, None] * self.Me0
        I = np.repeat(self.T, 3, 1).ravel()
        J = np.tile(self.T, (1, 3)).ravel()
        K = sp.csr_matrix((Ke.ravel(), (I, J)), shape=(self.n, self.n))
        rhs = np.zeros(self.n)
        np.add.at(rhs, self.T.ravel(), np.repeat(2.0 * D * self.A / 3.0, 3))
        snew = spsolve(K, rhs)
        bad = ~np.isfinite(snew)
        snew[bad] = self.s[bad]
        self.s = np.clip(np.maximum(snew, self.s), 0.0, 1.0)
        self.tm["phase"] += time.perf_counter() - t0

    def step(self, t_prev, t_val, jump):
        self.substep_load(t_prev, t_val)
        psiI, psiII, psip_tens = self.energies()
        sq = np.clip(self.s_qp(), 0.0, 1.0)
        gq = (1.0 - sq) ** 2 + self.p["eta_stab"]
        psid = (gq * psip_tens[:, None]).max(1)
        self.HI = np.maximum(self.HI, psiI)
        self.HII = np.maximum(self.HII, psiII)
        self.abar += jump * np.maximum(0.0, psid - self.psid_prev)
        self.psid_prev = psid
        self.solve_phase()

    def row_extra(self):
        return {}

    def tip(self):
        p = self.p
        x, y = self.X[:, 0], self.X[:, 1]
        m = (x > p["tip"][0] - p["l0"]) & (np.abs(y - p["tip"][1]) < 3.0 * p["l0"]) & (self.s > 0.5)
        return max(p["tip"][0], float(x[m].max()) if m.any() else p["tip"][0])

    def save(self, path, cycle, rows):
        np.savez_compressed(path, s=self.s, ep=self.ep, ep33=self.ep33, peq=self.peq, al=self.al, al33=self.al33, HI=self.HI,
                            HII=self.HII, abar=self.abar, psid_prev=self.psid_prev, u=self.u, cycle=cycle,
                            rows=json.dumps(rows))

    def load(self, path):
        z = np.load(path, allow_pickle=False)
        for k in ("s", "ep", "ep33", "peq", "al", "al33", "HI", "HII", "abar", "psid_prev", "u"):
            setattr(self, k, z[k].copy())
        return int(z["cycle"]), json.loads(str(z["rows"]))

    def run(self, out, jump=None, n_total=60000, stop_x=None, resume=True, log=print, ckpt_every=10, max_blocks=None, snap_cycles=()):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        snap_set = {int(c) for c in snap_cycles if int(c) > 0}
        p = self.p
        jump = self.jump if jump is None else jump
        stop_x = p["stop_x"] if stop_x is None else stop_x
        Fmax = p["F3D"] / p["thick"]
        Fmin = p["R"] * Fmax
        half = p["steps"] // 2
        loads = np.concatenate([np.linspace(Fmin, Fmax, half + 1), np.linspace(Fmax, Fmin, half + 1)[1:]])
        cycle, rows = 0, []
        ck = out / "ckpt.npz"
        if resume and ck.exists():
            cycle, rows = self.load(ck)
            log(f"resumed at cycle {cycle}")
        t_prev = Fmin
        wall0 = rows[-1]["time_s"] if rows else 0.0
        t0 = time.perf_counter()
        nb = 0
        while cycle < n_total:
            act = min(jump, n_total - cycle)
            for t_val in loads:
                self.step(t_prev, float(t_val), act)
                t_prev = float(t_val)
            cycle += act
            xt = self.tip()
            row = dict(cycle=cycle, time_s=wall0 + time.perf_counter() - t0, delta_a_mm=xt - p["tip"][0], tip_x_mm=xt,
                       s_max=float(self.s.max()), alpha_p_max=float(self.peq.max()), alphabar_max=float(self.abar.max()),
                       fatigue_f=float(self.fdeg(self.abar.max())))
            row.update(self.row_extra())
            rows.append(row)
            nb += 1
            if cycle in snap_set:
                np.savez_compressed(out / f"snap_N{cycle}.npz", cycle=int(cycle), s=self.s, nodes=self.X, tris=self.T,
                                    ep_eq=self.peq, abar=self.abar)
            if nb % 5 == 0 or cycle <= 3 * jump:
                log(f"N={cycle} da={row['delta_a_mm']:.3f} s_max={row['s_max']:.3f} abar={row['alphabar_max']:.1f} "
                    f"f={row['fatigue_f']:.4f} wall={row['time_s']:.0f}s solves={self.nsolve}")
            if nb % ckpt_every == 0 or xt >= stop_x:
                with open(out / "cycle_summary.csv", "w", newline="") as fh:
                    wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
                    wr.writeheader()
                    wr.writerows(rows)
                self.save(ck, cycle, rows)
            if xt >= stop_x or (max_blocks and nb >= max_blocks):
                break
        with open(out / "cycle_summary.csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        self.save(ck, cycle, rows)
        np.savez_compressed(out / "final_state.npz", s=self.s, nodes=self.X, tris=self.T, ep_eq=self.peq, abar=self.abar)
        (out / "timing.json").write_text(json.dumps(dict(tm=self.tm, nsolve=self.nsolve, npicard=self.npicard), indent=1))
        return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", default="data/reference/ct_xie/CT_mesh_julia.msh")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jump", type=int, default=100)
    ap.add_argument("--n-total", type=int, default=60000)
    ap.add_argument("--stop-x", type=float, default=36.0)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--max-blocks", type=int, default=0)
    ap.add_argument("--C", type=float, default=None)
    ap.add_argument("--gam", type=float, default=None)
    ap.add_argument("--snap-cycles", default="", help="comma-separated cycle numbers to save snap_N<cycle>.npz")
    a = ap.parse_args()
    par = {}
    if a.C is not None:
        par["C"] = a.C
    if a.gam is not None:
        par["gam"] = a.gam
    snap_cycles = [int(c) for c in a.snap_cycles.split(",") if c.strip()]
    fe = CTXie(a.mesh, jump=a.jump, par=par or None)
    print(f"nodes {fe.n}, elements {fe.ne}, pardiso {_HAVE_PARDISO}, fixed node {fe.fix_node} at {fe.X[fe.fix_node]}, "
          f"edges up/lo {len(fe.edges_up)}/{len(fe.edges_lo)}", flush=True)
    fe.run(a.out, jump=a.jump, n_total=a.n_total, stop_x=a.stop_x, resume=not a.no_resume, log=lambda s: print(s, flush=True),
           max_blocks=a.max_blocks or None, snap_cycles=snap_cycles)


if __name__ == "__main__":
    main()

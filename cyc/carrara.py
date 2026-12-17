from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch

CRACK_SET = 0.95


@dataclass
class Golahmar:
    E: float = 210000.0
    nu: float = 0.3
    gc: float = 2.7
    l0: float = 0.004
    kappa: float = 1e-7
    alpha_T: float = 56.25
    split: str = "amor"
    alpha_kind: str = "g_psi0"
    fatigue_fn: str = "asymptotic"
    kappa_f: float = 0.5
    alpha_e: float = 0.0
    plane: str = "strain"

    @property
    def lam(self):
        if self.plane == "stress":
            return self.E * self.nu / (1 - self.nu ** 2)
        return self.E * self.nu / ((1 + self.nu) * (1 - 2 * self.nu))

    @property
    def mu(self):
        return self.E / (2 * (1 + self.nu))

    @property
    def K(self):
        return self.lam + 2 * self.mu / 3


def fatigue_f(abar, aT, kind="asymptotic", kappa=0.5):

    if kind == "log":
        s = (1 - kappa * torch.log10(abar.clamp(min=aT) / aT)).clamp(min=0)
        return s * s
    return torch.where(abar > aT, (2 * aT / (abar + aT)) ** 2, torch.ones_like(abar))


class Discrete:
    def __init__(self, mesh, mat: Golahmar):
        self.mesh, self.mat = mesh, mat
        t = mesh.t
        self.T, self.A, self.G, self.Ke, self.Me = t["T"], t["area"], t["grads"], t["Ke"], t["Me"]
        self.Me1 = self.Me.sum(2)
        self.eps0 = None

    def set_eigenstrain(self, exx, eyy, exy):

        self.eps0 = torch.stack([torch.as_tensor(e, dtype=self.A.dtype, device=self.A.device)
                                 for e in (exx, eyy, exy)], 1)

    def strains(self, u, v):
        ue, ve = u[self.T], v[self.T]
        G = self.G
        e = ((ue * G[:, :, 0]).sum(1), (ve * G[:, :, 1]).sum(1),
             0.5 * ((ue * G[:, :, 1]).sum(1) + (ve * G[:, :, 0]).sum(1)))
        if self.eps0 is None:
            return e
        e0 = self.eps0.to(e[0].dtype)
        return e[0] - e0[:, 0], e[1] - e0[:, 1], e[2] - e0[:, 2]

    def gcell(self, d):
        return (1 - d[self.T].clamp(0, 1).mean(1)) ** 2 + self.mat.kappa

    def split(self, exx, eyy, exy):
        mat = self.mat
        tr = exx + eyy
        if mat.split == "amor":
            dev2 = (exx - tr / 3) ** 2 + (eyy - tr / 3) ** 2 + (tr / 3) ** 2 + 2 * exy ** 2
            pos = 0.5 * mat.K * tr.clamp(min=0) ** 2 + mat.mu * dev2
            neg = 0.5 * mat.K * tr.clamp(max=0) ** 2
            return pos, neg
        if mat.split == "iso":
            return self.psi0(exx, eyy, exy), torch.zeros_like(tr)
        if mat.split == "notension":
            return self._notension(exx, eyy, exy)
        q = 0.25 * (exx - eyy) ** 2 + exy ** 2
        r = torch.sqrt(q.clamp(min=1e-300))
        e1, e2 = 0.5 * tr + r, 0.5 * tr - r
        both = 0.5 * tr * tr + 2 * q
        p2 = torch.where(e2 >= 0, both, torch.where(e1 <= 0, torch.zeros_like(tr), e1 * e1))
        pos = 0.5 * mat.lam * tr.clamp(min=0) ** 2 + mat.mu * p2
        neg = 0.5 * mat.lam * tr.clamp(max=0) ** 2 + mat.mu * (both - p2)
        return pos, neg

    def _notension(self, exx, eyy, exy):

        mat = self.mat
        E, nu = mat.E, mat.nu
        tr = exx + eyy
        q = 0.25 * (exx - eyy) ** 2 + exy ** 2
        r = torch.sqrt(q.clamp(min=1e-300))
        s = torch.sort(torch.stack([0.5 * tr + r, 0.5 * tr - r, torch.zeros_like(tr)], 1), dim=1,
                       descending=True)[0]
        s1, s2, s3 = s[:, 0], s[:, 1], s[:, 2]
        psi0 = self.psi0(exx, eyy, exy)
        uni = 0.5 * E * s3 * s3
        bi = 0.5 * E / (1 - nu * nu) * (s2 * s2 + s3 * s3 + 2 * nu * s2 * s3)
        neg = torch.where(mat.lam * tr + 2 * mat.mu * s1 <= 0, psi0,
                          torch.where(s3 >= 0, torch.zeros_like(tr), torch.where(s2 + nu * s3 >= 0, uni, bi)))
        return psi0 - neg, neg

    def psi0(self, exx, eyy, exy):
        mat = self.mat
        tr = exx + eyy
        return 0.5 * mat.lam * tr * tr + mat.mu * (exx * exx + eyy * eyy + 2 * exy * exy)

    def elastic(self, u, v, gc):
        pos, neg = self.split(*self.strains(u, v))
        return (self.A * (gc * pos + neg)).sum()

    def damage(self, d, H, f):
        mat = self.mat
        de = d[self.T]
        md = torch.einsum("eij,ej->ei", self.Me, de)
        kd = torch.einsum("eij,ej->ei", self.Ke, de)
        surf = mat.gc * f * ((de * md).sum(1) / (2 * mat.l0) + 0.5 * mat.l0 * (de * kd).sum(1))
        bulk = H * (self.A - 2 * (self.Me1 * de).sum(1) + (de * md).sum(1))
        return (surf + bulk).sum()

    def damage_diag(self, H, f):
        mat = self.mat
        loc = (mat.gc * f / mat.l0 + 2 * H)[:, None] * torch.diagonal(self.Me, dim1=1, dim2=2) \
            + (mat.gc * f * mat.l0)[:, None] * torch.diagonal(self.Ke, dim1=1, dim2=2)
        return torch.zeros(self.mesh.n_nodes, dtype=H.dtype, device=H.device) \
            .index_add_(0, self.T.reshape(-1), loc.reshape(-1))

    def gamma(self, d):

        de = d[self.T]
        l0 = self.mat.l0
        return float((de * torch.einsum("eij,ej->ei", self.Me, de)).sum() / (2 * l0)
                     + 0.5 * l0 * (de * torch.einsum("eij,ej->ei", self.Ke, de)).sum())


class FatigueState:


    def __init__(self, D: Discrete):
        kw = dict(dtype=D.A.dtype, device=D.A.device)
        ne = D.mesh.n_elems
        self.D = D
        self.H = torch.zeros(ne, **kw)
        self.alpha = torch.zeros(ne, **kw)
        self.abar = torch.zeros(ne, **kw)

    walker = None
    eps_res = None

    @staticmethod
    def _e1(exx, eyy, exy):
        return 0.5 * (exx + eyy) + torch.sqrt((0.25 * (exx - eyy) ** 2 + exy ** 2).clamp(min=1e-300))

    def reff(self, eps_max):

        R = self.walker[1]
        res = self.eps_res if self.eps_res is not None else tuple(torch.zeros_like(e) for e in eps_max)
        e_min = tuple(r + R * (e - r) for e, r in zip(eps_max, res))
        hi, lo = self._e1(*eps_max), self._e1(*e_min)
        one = torch.ones_like(hi)
        opened = R * one
        return torch.where(hi < 0, one, torch.where(lo <= 0, 0 * one, opened))

    def trial(self, u, v, d):

        eps = self.D.strains(u, v)
        psi = self.D.split(*eps)[0] if self.D.mat.alpha_kind == "psi_plus" else self.D.psi0(*eps)
        a = self.D.gcell(d) * psi
        if self.walker is not None:
            re = self.reff(eps)
            if os.environ.get("CYC_DBG"):
                m = a > 0.1 * a.max()
                q = torch.quantile(re[m].float(), torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0], device=re.device)).tolist()
                print(f"  [walker] amax={float(a.max()):.3e} n={int(m.sum())} Reff q0/10/50/90/100={['%.2f' % x for x in q]}")
            return a, self.abar + a * (1 - re).clamp(min=0) ** self.walker[0]
        ae = self.D.mat.alpha_e
        prev = self.alpha.clamp(min=ae) if ae > 0 else self.alpha
        return a, self.abar + (a - prev).clamp(min=0)

    def f(self, abar):
        mat = self.D.mat
        return fatigue_f(abar, mat.alpha_T, mat.fatigue_fn, mat.kappa_f)

    def driving(self, H, u, v):
        return torch.maximum(H, self.D.split(*self.D.strains(u, v))[0])


def crack_set(d_prev, fixed0):
    return fixed0 | (d_prev >= CRACK_SET)

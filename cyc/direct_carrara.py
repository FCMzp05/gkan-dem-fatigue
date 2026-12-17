from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from pypardiso.pardiso_wrapper import PyPardisoError

from .carrara import Discrete

class _SPDPattern:


    def __init__(self, edofs, n):
        from pypardiso import PyPardisoSolver
        k = edofs.shape[1]
        self.n = n
        self.r = np.repeat(edofs, k, 1).ravel()
        self.c = np.tile(edofs, (1, k)).ravel()
        up = self.r <= self.c
        key = self.r[up].astype(np.int64) * n + self.c[up]
        ukey, pos = np.unique(key, return_inverse=True)
        self.up = np.flatnonzero(up)
        self.pos = pos
        rows, cols = ukey // n, ukey % n
        self.indptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=n))]).astype(np.int32)
        self.indices = cols.astype(np.int32)
        self.ia, self.ja = self.indptr + 1, self.indices + 1
        self.nnz = len(ukey)
        self.diag = np.searchsorted(ukey, np.arange(n, dtype=np.int64) * (n + 1))
        self.ps = PyPardisoSolver(mtype=2)
        self.ps.set_iparm(1, 1)
        self.ps.set_iparm(2, 3)
        self.ps.set_iparm(10, 8)
        self.analysed = False

    def solve(self, ke, fixed, x_fixed, f):

        vals = ke.reshape(-1)
        fr, fc = fixed[self.r], fixed[self.c]
        rhs = f.copy()
        cpl = ~fr & fc
        rhs -= np.bincount(self.r[cpl], vals[cpl] * x_fixed[self.c[cpl]], minlength=self.n)
        keep = ~(fr | fc)[self.up]
        data = np.bincount(self.pos[keep], vals[self.up][keep], minlength=self.nnz)
        data[self.diag[fixed]] = 1.0
        rhs[fixed] = x_fixed[fixed]
        try:
            return self._factor_solve(data, rhs)
        except PyPardisoError as e:
            if self.ps.mtype != 2 or e.value != -4:
                raise
            self.free()
            self.ps.set_matrix_type(-2)
            return self._factor_solve(data, rhs)

    def _call(self, phase, data, b):
        import ctypes
        ps, i32 = self.ps, ctypes.POINTER(ctypes.c_int32)
        f64 = ctypes.POINTER(ctypes.c_double)
        x = np.zeros_like(b)
        err = ctypes.c_int32(0)
        ps._mkl_pardiso(ps.pt.ctypes.data_as(ctypes.POINTER(ps._pt_type[0])), ctypes.byref(ctypes.c_int32(1)),
                        ctypes.byref(ctypes.c_int32(1)), ctypes.byref(ctypes.c_int32(ps.mtype)),
                        ctypes.byref(ctypes.c_int32(phase)), ctypes.byref(ctypes.c_int32(self.n)),
                        data.ctypes.data_as(f64), self.ia.ctypes.data_as(i32), self.ja.ctypes.data_as(i32),
                        ps.perm.ctypes.data_as(i32), ctypes.byref(ctypes.c_int32(1)), ps.iparm.ctypes.data_as(i32),
                        ctypes.byref(ctypes.c_int32(0)), b.ctypes.data_as(f64), x.ctypes.data_as(f64),
                        ctypes.byref(err))
        if err.value != 0:
            raise PyPardisoError(err.value)
        return x

    def _factor_solve(self, data, b):
        if not self.analysed:
            self._call(11, data, b)
            self.analysed = True
        return self._call(23, data, b)

    def free(self):
        if self.analysed:
            try:
                self._call(0, np.zeros(1), np.zeros(1))
            except Exception:
                pass
            self.analysed = False


class DirectSolver:
    def __init__(self, D: Discrete, fixed_u, fixed_v):
        self.D = D
        m = D.mesh
        self.T, self.n = m.tris, m.n_nodes
        self.area = D.A.cpu().numpy()
        G = D.G.cpu().numpy()
        ne = len(self.T)
        B = np.zeros((ne, 3, 6))
        B[:, 0, :3] = G[:, :, 0]
        B[:, 1, 3:] = G[:, :, 1]
        B[:, 2, :3] = G[:, :, 1]
        B[:, 2, 3:] = G[:, :, 0]
        self.B = B
        self.Bt = torch.as_tensor(B)
        self.At = torch.as_tensor(self.area)
        self.dofs = np.concatenate([self.T, self.T + self.n], 1)
        self.dofs_t = torch.as_tensor(self.dofs)
        self.fixed_mask = np.concatenate([fixed_u, fixed_v])
        self.free, self.fixed = np.flatnonzero(~self.fixed_mask), np.flatnonzero(self.fixed_mask)
        self.Ke, self.Me = D.Ke.cpu().numpy(), D.Me.cpu().numpy()
        self.Me1 = self.Me.sum(2)
        self.pat_u = _SPDPattern(self.dofs, 2 * self.n)
        self.pat_d = _SPDPattern(self.T, self.n)
        self.switch_iters = 0

    def __del__(self):
        for p in (getattr(self, "pat_u", None), getattr(self, "pat_d", None)):
            if p is not None:
                p.free()

    def _strain(self, w):
        e = (self.Bt * torch.as_tensor(w)[self.dofs_t][:, None, :]).sum(-1)
        if self.D.eps0 is None:
            return e
        e0 = self.D.eps0.cpu().to(e.dtype)
        return e - torch.stack([e0[:, 0], e0[:, 1], 2 * e0[:, 2]], 1)

    def _ke(self, C):

        Bt = self.Bt
        return (self.At[:, None, None] * (Bt.transpose(1, 2) @ C @ Bt)).numpy()

    def _psi(self, gc, eps):
        pos, neg = self.D.split(eps[:, 0], eps[:, 1], 0.5 * eps[:, 2])
        return gc * pos + neg

    def _element_tangent(self, gc, w):

        g = torch.as_tensor(gc)
        eps = self._strain(w).requires_grad_(True)
        (sig,) = torch.autograd.grad(self._psi(g, eps).sum(), eps, create_graph=True)
        cols = [torch.autograd.grad(sig[:, k].sum(), eps, retain_graph=k < 2)[0] for k in range(3)]
        return sig.detach(), torch.stack(cols, 2)

    def _energy(self, gc, w):
        with torch.no_grad():
            return float((self.At * self._psi(torch.as_tensor(gc), self._strain(w))).sum())

    def solve_u_newton(self, gc, w0, w_bc, rtol=1e-9, max_iter=50):

        w = w0.copy()
        w[self.fixed] = w_bc[self.fixed]
        self.switch_iters = 0
        zero = np.zeros(2 * self.n)
        for it in range(max_iter):
            sig, C = self._element_tangent(gc, w)
            fe = (self.At[:, None] * (self.Bt.transpose(1, 2) @ sig[:, :, None])[:, :, 0]).numpy()
            r = np.bincount(self.dofs.ravel(), fe.ravel(), minlength=2 * self.n)
            rf = r[self.free]
            ref = np.abs(r[self.fixed]).max() + 1e-300
            if np.abs(rf).max() <= rtol * ref:
                break
            dw = self.pat_u.solve(self._ke(C), self.fixed_mask, zero, -r)
            self.switch_iters += 1
            e0, slope, t = self._energy(gc, w), float(r @ dw), 1.0
            while t > 1e-4 and self._energy(gc, w + t * dw) > e0 + 1e-4 * t * slope + 1e-14 * abs(e0):
                t *= 0.5
            w += t * dw
        return w

    def solve_u(self, gc, w_prev, w_bc, max_switch=1):

        if self.D.mat.split != "amor":
            return self.solve_u_newton(gc, w_prev, w_bc)
        assert self.D.eps0 is None, "eigenstrain needs the Newton solve (split != amor)"
        w0 = w_prev.copy()
        w0[self.fixed] = w_bc[self.fixed]
        sign, self.switch_iters = None, 0
        while self.switch_iters < max_switch:
            tr = np.einsum("ek,ek->e", self.B[:, 0] + self.B[:, 1], w0[self.dofs])
            new = tr >= 0
            if sign is not None and np.array_equal(new, sign):
                break
            sign = new
            w0 = self._solve_switch(gc, tr, w_bc)
            self.switch_iters += 1
        return w0

    def _solve_switch(self, gc, tr, w_bc):
        mat = self.D.mat
        kv = mat.K * np.where(tr >= 0, gc, 1.0)
        c11, c12, c66 = kv + 4 * mat.mu * gc / 3, kv - 2 * mat.mu * gc / 3, mat.mu * gc
        z = np.zeros_like(gc)
        C = np.stack([np.stack([c11, c12, z], 1), np.stack([c12, c11, z], 1), np.stack([z, z, c66], 1)], 1)
        return self.pat_u.solve(self._ke(torch.as_tensor(C)), self.fixed_mask, w_bc, np.zeros(2 * self.n))

    def solve_d(self, H, f, fixed):

        mat = self.D.mat
        a = mat.gc * f
        ke = (a / mat.l0 + 2 * H)[:, None, None] * self.Me + (a * mat.l0)[:, None, None] * self.Ke
        b = np.bincount(self.T.ravel(), (2 * H[:, None] * self.Me1).ravel(), minlength=self.n)
        return self.pat_d.solve(ke, fixed, np.ones(self.n), b)

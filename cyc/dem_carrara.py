from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .gkan import GKAN, make_graph
from .optim import FusedLBFGS, GraphedLBFGS


@dataclass
class DEMConfig:
    neurons: int = 32
    mpnn: int = 2
    iter_init: int = 2000
    iter_u_max: int = 300
    iter_d_max: int = 300
    u_res_tol: float = 0.1
    u_e_tol: float = 0.0
    u_e_forcing: float = 0.0
    d_res_tol: float = 1e-3
    d_e_tol: float = 0.0
    d_e_forcing: float = 0.0
    d_e_power: float = 1.0
    check_every: int = 10
    keep_history: bool = True
    seed: int = 0
    compile: str = "loss"
    net_dtype: str = "float32"
    restarts: int = 0


class DEM:
    def __init__(self, C, cfg: DEMConfig):
        self.C, self.D, self.cfg = C, C.D, cfg
        m = C.mesh
        dev, f64 = m.device, dict(dtype=torch.float64, device=m.device)
        ndt = getattr(torch, cfg.net_dtype)
        self.graph = make_graph(m, ndt)
        x = m.t["nodes"]
        lo, hi = x.min(0).values, x.max(0).values
        self.xn = ((x - lo) / (hi - lo) * 2 - 1).float()
        self.fixed_u = torch.as_tensor(C.fixed_u, device=dev)
        self.fixed_v = torch.as_tensor(C.fixed_v, device=dev)
        self.mask_u, self.mask_v = (~self.fixed_u).double(), (~self.fixed_v).double()
        self.lift_v = torch.as_tensor(C.lift_v, **f64)
        self.lift_u = torch.as_tensor(getattr(C, "lift_u", np.zeros(len(C.lift_v))), **f64)
        self.lift = (self.lift_u + self.lift_v).float()
        self.h = torch.sqrt(m.t["lumped"])
        self.area = float(m.t["area"].sum())
        torch.manual_seed(cfg.seed)
        kw = dict(neurons=cfg.neurons, mpnn=cfg.mpnn, hidden=1, degree=3)
        self.nu_in, self.nd_in = 5, 5
        Opt = FusedLBFGS if dev.type == "cuda" else GraphedLBFGS
        if cfg.compile != "none":
            torch._dynamo.reset()
        cl = (lambda f: torch.compile(f, dynamic=False)) if cfg.compile == "loss" else (lambda f: f)
        cn = (lambda f: torch.compile(f, dynamic=False)) if cfg.compile == "net" else (lambda f: f)
        n, ne = m.n_nodes, m.n_elems
        self.force = bool(getattr(C, "FORCE", False)) and self.D.eps0 is not None
        self.pin_at = {}
        self.slots = {}
        self.last_pin = 0.0
        self.net_u, self.fu, self.ou, self.Iu = {}, {}, {}, {}
        for s in (1, -1):
            self.net_u[s] = GKAN(self.nu_in, 4 if self.force else 2, **kw).to(dev, ndt)
            self.fu[s] = cn(self.net_u[s])
            self.Iu[s] = {"feats": torch.zeros(n, self.nu_in, device=dev, dtype=ndt), "amp": torch.zeros((), **f64),
                          "gc": torch.zeros(ne, **f64), "scale": torch.zeros((), **f64), "P": torch.zeros((), **f64),
                          "V0": torch.zeros((), **f64), "ramp": torch.zeros((), **f64)}
            self.ou[s] = Opt(self.net_u[s], cl(self._loss_u(s)), self.Iu[s], 20)
        self.net_d = GKAN(self.nd_in, 1, **kw).to(dev, ndt)
        self.fd = cn(self.net_d)
        self.Id = {"feats": torch.zeros(n, self.nd_in, device=dev, dtype=ndt), "c": torch.zeros(n, **f64),
                   "H": torch.zeros(ne, **f64), "f": torch.zeros(ne, **f64),
                   "e0": torch.zeros((), **f64), "scale": torch.zeros((), **f64)}
        self.od = Opt(self.net_d, cl(self._loss_d), self.Id, 20)
        self._ures = cl(self._u_res_max)
        self.fresh = {1: True, -1: True, "d": True}
        self.evals = [0, 0]
        self.d_converged = True

    def snapshot(self):

        sd = lambda net: {k: v.detach().clone() for k, v in net.state_dict().items()}
        return {"u1": sd(self.net_u[1]), "u-1": sd(self.net_u[-1]), "d": sd(self.net_d), "evals": list(self.evals),
                "pin_at": dict(self.pin_at), "slots": dict(self.slots)}

    def restore(self, snap):
        self.net_u[1].load_state_dict(snap["u1"])
        self.net_u[-1].load_state_dict(snap["u-1"])
        self.net_d.load_state_dict(snap["d"])
        self.fresh = {k: False for k in self.fresh}
        self.evals = list(snap["evals"])
        self.pin_at = dict(snap.get("pin_at", {}))
        self.slots = dict(snap.get("slots", {}))

    def load_from(self, other: "DEM"):

        self.restore(other.snapshot())

    def _pin(self, a, b, I, steps=2):

        V, h = I["V0"], 1e-3 * I["amp"].abs()
        e = lambda x: self.D.elastic(x * a[0] + b[0], x * a[1] + b[1], I["gc"])
        for _ in range(steps):
            em, e0, ep = e(V - h), e(V), e(V + h)
            V = V - ((ep - em) / (2 * h) - I["P"]) / ((ep - 2 * e0 + em) / (h * h))
        return V

    def u_field(self, s, I):
        if self.force:
            return self.u_and_pin(s, I)[0]
        out = self.fu[s](I["feats"], self.graph).double()
        return I["amp"] * (self.lift_u + out[:, 0] * self.mask_u), I["amp"] * (self.lift_v + out[:, 1] * self.mask_v)

    def u_and_pin(self, s, I):
        out = self.fu[s](I["feats"], self.graph).double()
        U = I["amp"]
        a = (self.lift_u + out[:, 0] * self.mask_u, self.lift_v + out[:, 1] * self.mask_v)
        b = (U * out[:, 2] * self.mask_u, U * out[:, 3] * self.mask_v)
        V = self._pin(tuple(x.detach() for x in a), tuple(x.detach() for x in b), I).detach()
        return (V * a[0] + b[0], V * a[1] + b[1]), V

    def d_field(self, I):
        z = self.fd(I["feats"], self.graph).double().squeeze(-1)
        return I["c"] + (1.0 - I["c"]) * torch.sigmoid(z - 4.0)

    def _loss_u(self, s):
        if self.force:
            def loss(I):
                uv, V = self.u_and_pin(s, I)
                return (self.D.elastic(*uv, I["gc"]) - I["P"] * V) * I["scale"]
            return loss
        return lambda I: self.D.elastic(*self.u_field(s, I), I["gc"]) * I["scale"]

    def _loss_d(self, I):
        return (self.D.damage(self.d_field(I), I["H"], I["f"]) - I["e0"]) * I["scale"]

    def _budget(self, k, n):
        if self.fresh[k]:
            self.fresh[k] = False
            return max(n, self.cfg.iter_init)
        return n

    def _u_res_max(self, s, I, gc, scale):
        with torch.no_grad():
            u, v = self.u_field(s, I)
        ru, rv = torch.func.grad(self.D.elastic, argnums=(0, 1))(u, v, gc)
        return (torch.maximum((ru * self.mask_u).abs(), (rv * self.mask_v).abs()) / scale).max()

    def u_res(self, s, amp, gc):
        return float(self._ures(s, self.Iu[s], gc, self.D.mat.E * abs(amp) / self.C.height * self.h))

    def pin_force(self, s, gc):

        with torch.no_grad():
            u, v = self.u_field(s, self.Iu[s])
        ru, rv = torch.func.grad(self.D.elastic, argnums=(0, 1))(u, v, gc)
        return float((ru * self.lift_u * (1 - self.mask_u)).sum() + (rv * self.lift_v * (1 - self.mask_v)).sum())

    def u_ok(self, s, amp, gc):
        return self.u_res(s, amp, gc) < self.cfg.u_res_tol

    def d_res(self, d, fixed, H, f):
        x = d.clone().requires_grad_(True)
        (r,) = torch.autograd.grad(self.D.damage(x, H, f), [x])
        rd = (r / self.D.damage_diag(H, f)).abs()
        return float(torch.where(fixed, torch.zeros_like(rd), rd).max())

    def slot(self, amp):

        if not self.force:
            return 1 if amp > 0 else -1
        if amp not in self.slots:
            assert len(self.slots) < 2, "force control with an eigenstrain: at most two load levels"
            self.slots[amp] = 1 if not self.slots else -1
            if self.slots[amp] == -1:
                self.net_u[-1].load_state_dict(self.net_u[1].state_dict())
                self.fresh[-1] = self.fresh[1]
        return self.slots[amp]

    def solve_u(self, d, amp, stag_err=None):

        c, s = self.cfg, self.slot(amp)
        e_tol = c.u_e_tol
        if c.u_e_forcing > 0 and stag_err is not None:
            e_tol = min(e_tol, c.u_e_forcing * stag_err)
        gc = self.D.gcell(d)
        feats = torch.stack([self.xn[:, 0], self.xn[:, 1], d.float(), self.fixed_v.float(), self.lift], 1)
        P, V0 = amp, 0.0
        if self.force:
            amp = (1 if P > 0 else -1) * self.C.V_REF
            V0 = self.pin_at.get(P, amp)
        big = lambda V: max([abs(V)] + [abs(x) for x in self.pin_at.values()])
        ramp = [big(V0) if self.force else abs(amp)]
        scale = self.C.height ** 2 / (self.D.mat.E * amp * amp * self.area)
        self.ou[s].set_inputs(feats=feats, amp=amp, gc=gc, scale=scale, P=P, V0=V0, ramp=ramp[0])
        first = self.fresh[s]
        n = self._budget(s, c.iter_u_max)
        last, calls, done = [None], [0], [False]

        def check():
            calls[0] += 1
            if calls[0] == 1 and not first:
                done[0] = self.u_ok(s, ramp[0], gc)
                return done[0]
            f = float(self.ou[s].f)
            stalled = e_tol > 0 and last[0] is not None and (last[0] - f) <= e_tol * abs(f)
            last[0] = f
            done[0] = stalled or self.u_ok(s, ramp[0], gc)
            return done[0]
        for rescale in range(4 if self.force else 1):
            it, ne, _ = self.ou[s].run(n, 0.0, keep_history=c.keep_history, check_every=c.check_every,
                                       check=check, check_first=not first)
            self.evals[0] += max(ne, 1)
            left, k = n - it, 0
            while not done[0] and k < c.restarts and left > c.check_every:
                k += 1
                self.ou[s].reset_memory()
                it, ne, _ = self.ou[s].run(left, 0.0, keep_history=True, check_every=c.check_every, check=check)
                self.evals[0] += ne
                left -= it
            if not self.force:
                break
            with torch.no_grad():
                V = float(self.u_and_pin(s, self.Iu[s])[1])
            if 0.5 <= big(V) / ramp[0] <= 2.0:
                break
            ramp[0], last[0], calls[0], first = big(V), None, 0, True
            self.ou[s].set_inputs(V0=V, ramp=ramp[0])
        with torch.no_grad():
            if self.force:
                uv, V = self.u_and_pin(s, self.Iu[s])
                self.pin_at[P] = self.last_pin = float(V)
                return uv
            return self.u_field(s, self.Iu[s])

    def solve_d(self, H, f, fixed, d_step, stag_err=None):

        c, D = self.cfg, self.D
        e_tol = c.d_e_tol
        if c.d_e_forcing > 0 and stag_err is not None:
            e_tol = min(e_tol, c.d_e_forcing * stag_err ** c.d_e_power)
        cset = fixed.double()
        feats = torch.stack([self.xn[:, 0], self.xn[:, 1], d_step.float(), cset.float(),
                             (H.new_zeros(len(d_step)).index_add_(0, D.T.reshape(-1),
                              (D.Me1 * f[:, None]).reshape(-1)) / self.C.mesh.t["lumped"]).float()], 1)
        scale = 1.0 / (D.mat.gc * self.C.height)
        self.od.set_inputs(feats=feats, c=cset, H=H, f=f, e0=D.damage(cset, H, f), scale=scale)
        first = self.fresh["d"]
        n = self._budget("d", c.iter_d_max)
        ok, last, calls = [False], [None], [0]

        def check():
            calls[0] += 1
            if e_tol > 0 and not (calls[0] == 1 and not first):
                fv = float(self.od.f)
                if last[0] is not None and (last[0] - fv) <= e_tol * abs(fv):
                    ok[0] = True
                    return True
                last[0] = fv
            with torch.no_grad():
                d = self.d_field(self.Id)
            ok[0] = self.d_res(d, fixed, H, f) < c.d_res_tol
            return ok[0]
        it, ne, _ = self.od.run(n, 0.0, keep_history=c.keep_history, check_every=c.check_every,
                                check=check, check_first=not first)
        self.evals[1] += max(ne, 1)
        self.d_converged = ok[0] or (e_tol > 0 and it < n)
        with torch.no_grad():
            return self.d_field(self.Id)

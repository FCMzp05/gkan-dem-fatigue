from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from epf import core, geom

COLS = ("cycle", "stag_its", "stag_max", "exit_cert", "exit_persist", "exit_cap", "u_uncert", "res_u_max")
TCOLS = ("cycle", "step", "V", "k", "ok", "res_rms", "res_max", "e_d", "e_dinf", "e_psi", "e_a", "e_pz", "evals",
         "a_max", "eq_max", "exit", "trial_gap", "r_stored", "r0", "cand", "ncand", "e_eq", "e_ac", "D_eq",
         "res_s", "evals_s", "s_ok")
NSTEP = 21


class _Dump:


    def _dump_start(self, out, ncyc, tag="steps"):
        self._dump_left, self._dump_buf, self._dump_path = ncyc, [], Path(out) / f"{tag}.npz"

    def _dump_step(self, eq, abar, H, s, eps):
        if getattr(self, "_dump_left", 0) > 0:
            self._dump_buf.append([x.detach().cpu().numpy().astype("float32") for x in (eq, abar, H, s, eps)])

    def _dump_cycle(self):
        if getattr(self, "_dump_left", 0) > 0:
            self._dump_left -= 1
            if self._dump_left == 0 or len(self._dump_buf) % (5 * NSTEP) == 0:
                import numpy as np
                cols = list(zip(*self._dump_buf))
                np.savez_compressed(self._dump_path, **{k: np.stack(v) for k, v in zip(("eq", "abar", "H", "s", "eps"), cols)})


class _CycleLog:


    def _log_init(self, out, resume=True):
        self._stat = dict(stag_its=0, stag_max=0, exit_cert=0, exit_persist=0, exit_cap=0, u_uncert=0, res_u_max=0.0)
        self._stat_rows, self._stat_path = [], Path(out) / "stagger.csv"
        ck = Path(out) / "ckpt.pt"
        if resume and ck.exists() and self._stat_path.exists():
            done = int(torch.load(ck, map_location="cpu")["cycle"])
            with open(self._stat_path, newline="") as fh:
                self._stat_rows = [{k: (float(v) if k == "res_u_max" else int(v)) for k, v in r.items()}
                                   for r in csv.DictReader(fh)][:done]

    def _log_step(self, k, how, res_u=0.0, uncert=False):
        s = self._stat
        s["stag_its"] += k
        s["stag_max"] = max(s["stag_max"], k)
        s["exit_" + how] += 1
        s["u_uncert"] += int(uncert)
        s["res_u_max"] = max(s["res_u_max"], res_u)

    def _log_flush(self):
        self._stat_rows.append(dict(cycle=len(self._stat_rows) + 1, **self._stat))
        for key in self._stat:
            self._stat[key] = 0 if key != "res_u_max" else 0.0
        if len(self._stat_rows) % 25 == 0:
            self._log_write()
        self._trace_write()

    def _trace_init(self, out, on, resume=True):
        self._trace_on, self._trace_rows, self._step = on, [], 0
        self._trace_path = Path(out) / "trace.csv"
        if on and not (resume and (Path(out) / "ckpt.pt").exists() and self._trace_path.exists()):
            with open(self._trace_path, "w", newline="") as fh:
                csv.DictWriter(fh, fieldnames=TCOLS).writeheader()

    def _trace_write(self):
        self._step = 0
        if not getattr(self, "_trace_on", False) or not self._trace_rows:
            return
        with open(self._trace_path, "a", newline="") as fh:
            csv.DictWriter(fh, fieldnames=TCOLS).writerows(self._trace_rows)
        self._trace_rows = []

    def _snap_init(self, out, snap_cycles=()):
        self._snap_dir = Path(out)
        self._snap_set = {int(c) for c in snap_cycles if int(c) > 0}

    def _snap_maybe(self, cyc):
        if not getattr(self, "_snap_set", None) or cyc not in self._snap_set:
            return
        import numpy as np
        M = self.M
        np.savez_compressed(
            self._snap_dir / f"snap_c{cyc}.npz",
            cycle=int(cyc),
            nodes=M.nodes.detach().cpu().numpy(),
            tris=M.T.detach().cpu().numpy(),
            s=self.s.detach().cpu().numpy().astype("float32"),
            eq=self.eq.detach().cpu().numpy().astype("float32"),
            abar=self.abar.detach().cpu().numpy().astype("float32"),
            H=self.H.detach().cpu().numpy().astype("float32"),
        )

    def _log_write(self):
        self._stat_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._stat_path, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=COLS)
            wr.writeheader()
            wr.writerows(self._stat_rows)


def make_fe(base):
    class StagFE(_CycleLog, _Dump, base):
        def configure_stagger(self, out, kmax=80, tau_s=1e-4, hist_rule="stagger", dump_at=(), dump_steps=0, cset=False,
                              snap_cycles=()):
            self.kmax, self.tau_s, self.hist_rule, self.use_cset = kmax, tau_s, hist_rule, bool(cset)
            self._out, self._dump_at, self._dump_n = Path(out), set(dump_at), dump_steps
            self._lev, self._lev_prev = [], []
            self._log_init(out)
            self._snap_init(out, snap_cycles)
            if 0 in self._dump_at:
                self._dump_start(self._out, self._dump_n, "steps_c0")

        def init_from_dem(self, path, out):

            st = torch.load(path, map_location="cpu", weights_only=False)
            d = {k: st[k].double().clone() for k in ("s", "ep", "ep33", "eq", "H", "abar", "aprev")}
            d.update(ux=st["u"][:, 0].double().clone(), uy=st["u"][:, 1].double().clone())
            torch.save(dict(d, cycle=0, src_cycle=int(st["cycle"])), Path(out) / "state_c0.pt")
            torch.save(dict(d, rows=[], cycle=0, evals=[0, 0]), Path(out) / "ckpt.pt")

        def solve_s_cset(self, P, f, s_in):
            import numpy as np, scipy.sparse as sp
            from epf.fe_direct import _SOLVE
            M = self.M
            c = (s_in >= 0.999).numpy()
            if not c.any():
                return self.solve_s(P, f)
            K = (f * core.GC * core.L0)[:, None, None] * M.Kg + (2 * P + f * core.GC / core.L0)[:, None, None] * M.Me
            A = sp.csr_matrix((K.numpy().ravel(), (self.sr, self.sc)), shape=(M.n, M.n))
            rhs = np.bincount(self.tri.ravel(), weights=np.repeat((2 * P * M.area / 3).numpy(), 3), minlength=M.n)
            free = ~c
            out = np.ones(M.n, dtype=np.float64)
            if free.any():
                out[free] = _SOLVE(A[free][:, free].tocsr(), rhs[free] - A[free][:, c].dot(np.ones(int(c.sum()))))
            return torch.from_numpy(out)

        def substep(self, V):
            M = self.M
            s_in, nit = self.s.clone(), 0
            for k in range(1, self.kmax + 1):
                ux, uy = self.solve_u(V, self.ux, self.uy)
                nit += self.nit
                self.ux, self.uy = torch.from_numpy(ux), torch.from_numpy(uy)
                eps = M.strain(self.ux, self.uy)
                ep, ep33, eq = M.return_map(eps, self.ep, self.ep33, self.eq, iters=30)
                psi_e, psi_p = M.energies(eps, ep, ep33, eq)
                psi = psi_e + core.ETA_P * psi_p
                if k == 1:
                    alpha = M.g_q0(s_in) * psi
                    abar = self.abar + (alpha - self.aprev).clamp_min(0.0)
                    f = core.fatigue_f(abar)
                    Hk = torch.maximum(self.H, psi)
                else:
                    Hk = torch.maximum(Hk if self.hist_rule == "stagger" else self.H, psi)
                s_old = self.s
                s_new = self.solve_s_cset(Hk, f, s_in) if self.use_cset else self.solve_s(Hk, f)
                self.evals[1] += 1
                self.s = torch.clamp(torch.maximum(s_new, s_in), 0.0, 1.0)
                err = float(torch.linalg.norm(self.s - s_old) / (torch.linalg.norm(self.s) + 1e-30))
                if self.kmax == 1 or err <= self.tau_s:
                    break
            self._log_step(k, "cert" if (self.kmax == 1 or err <= self.tau_s) else "cap")
            self.ep, self.ep33, self.eq = ep, ep33, eq
            self.H, self.abar, self.aprev = Hk, abar, alpha
            self.nit = nit
            if self._dump_at:
                self._lev.append((self.ux.clone(), self.uy.clone()))
                self._dump_step(self.eq, self.abar, self.H, self.s, eps)

        def tip(self):
            self._log_flush()
            cyc = len(self._stat_rows)
            self._snap_maybe(cyc)
            self._dump_cycle()
            if cyc in self._dump_at:
                torch.save(dict(s=self.s, ep=self.ep, ep33=self.ep33, eq=self.eq, H=self.H, abar=self.abar, aprev=self.aprev,
                                ux=self.ux, uy=self.uy, lev=self._lev, lev_prev=self._lev_prev, cycle=cyc),
                           self._out / f"state_c{cyc}.pt")
                self._dump_start(self._out, self._dump_n, f"steps_c{cyc}")
            self._lev_prev, self._lev = self._lev, []
            return super().tip()

    return StagFE


def make_dem(base):
    class StagDEM(_CycleLog, _Dump, base):
        _res_log = None

        def configure_stagger(self, out, kmax=80, exit_mode="persist", tau_s=1e-4, tau_p=1e-3, q=3, tau_g=3e-2,
                              nu=125, cert="none", hist_rule="stagger", inc="d", resume=True, nu_init=0, trace=False,
                              transfer=False, dump_steps=0, tau_h=1e-2, n_init=1, nd=19, d_cert="proj",
                              cold_early_stop=False, skip_s_unchanged=False, snap_cycles=()):
            self.kmax, self.exit_mode, self.tau_s, self.tau_p, self.q, self.tau_g = kmax, exit_mode, tau_s, tau_p, q, tau_g
            self.nu, self.cert, self.hist_rule, self.inc, self.nu_init = nu, cert, hist_rule, inc, nu_init
            self.transfer, self.tau_h, self.n_init, self.nd, self.d_cert = transfer, tau_h, n_init, nd, d_cert
            self.cold_early_stop = bool(cold_early_stop)
            self.skip_s_unchanged = bool(skip_s_unchanged)
            self._H_last_s, self._f_last_s = None, None
            self._eq_c0, self._abar_c0, self._D_eq, self._D_a = None, None, 0.0, 0.0
            self._log_init(out, resume)
            self._snap_init(out, snap_cycles)
            self._trace_init(out, trace, resume)
            if dump_steps:
                self._dump_start(out, dump_steps)

        def init_from_fe(self, path, out):

            import numpy as np
            M, dev = self.M, self.M.dev
            st = torch.load(path, map_location="cpu", weights_only=False)
            half = (NSTEP - 1) // 2
            loads = np.concatenate([np.linspace(0.0, core.UMAX, half + 1), np.linspace(core.UMAX, 0.0, half + 1)[1:]])

            def z_of(k, ux, uy):
                V = float(loads[k])
                bc = torch.zeros(M.n, dtype=torch.float64)
                bc[M.top.cpu()] = V * M.topw.cpu()
                return torch.stack([ux / core.UMAX, (uy - bc) / core.UMAX], 1).reshape(-1).to(dev)

            zs = {k: z_of(k, *st["lev"][k]) for k in range(len(st["lev"]))}
            zs2 = {k: z_of(k, *st["lev_prev"][k]) for k in range(len(st["lev_prev"]))}
            t = lambda k: st[k].to(dev)
            torch.save(dict(s=t("s"), ep=t("ep"), ep33=t("ep33"), eq=t("eq"), H=t("H"), abar=t("abar"), aprev=t("aprev"),
                            u=torch.stack([st["ux"], st["uy"]], 1).to(dev), theta=self.uopt.theta.clone(), zstore=zs,
                            zstore2=zs2, Vprev=0.0, rows=[], cycle=int(st["cycle"]), evals=[0, 0], iters=[0, 0]),
                       Path(out) / "ckpt.pt")

        def _eval_res(self, z=None):
            r = super()._eval_res(z)
            if self._res_log is not None:
                self._res_log.append(r)
            return r

        def _candidates(self, V, guess):

            if guess is None or not self.transfer:
                return guess
            cl = list(guess) if isinstance(guess, (list, tuple)) else [guess]
            j = self._step - 1
            if j in self.zstore and j in self.zstore2:
                c = self.zstore[j] - self.zstore2[j]
                cl.append(cl[0] + c)
                if V > 0.0 and self.Vprev > 0.0:
                    cl.append(cl[0] + (V / self.Vprev) * c)
            cl.append(self.zu())
            return cl

        def substep(self, V, guess=None):
            M = self.M
            s_in = self.s.clone()
            g_in = M.g_q0(s_in)
            w = M.area.sqrt()
            small_run, how = 0, "cap"
            cap = self.nu if self.exit_mode == "persist" else None
            cold = self.nu_init > 0 and (self._step not in self.zstore or len(self._stat_rows) < self.n_init)
            if self._eq_c0 is None:
                self._eq_c0, self._abar_c0 = self.eq.clone(), self.abar.clone()
            guess = self._candidates(V, guess)
            ncand = len(guess) if isinstance(guess, (list, tuple)) else 1
            s_called = False
            for k in range(1, self.kmax + 1):
                e0 = self.evals[0]
                self._res_log = [] if k == 1 else None
                u_tol = None if (self.cert != "inc" or (self.cold_early_stop and cold and k == 1)) else 0.0
                ok = self.solve_u(V, guess if k == 1 else None, tol=u_tol,
                                  max_iter=self.nu_init if (cold and k == 1) else cap)
                if k == 1:
                    rc, self._res_log = self._res_log[:ncand], None
                ux, uy = self.fields()
                with torch.no_grad():
                    if k == 1 and self.cert == "inc":
                        z0 = self.Iu["zprev"]
                        e_0 = M.strain(core.UMAX * z0[:, 0] * M.mask_x, self.Iu["bc"] + core.UMAX * z0[:, 1] * M.mask_y)
                        p0, p330, eq_old = M.return_map(e_0, self.ep, self.ep33, self.eq)
                        pe0, pp0 = M.energies(e_0, p0, p330, eq_old)
                        psi_old = pe0 + core.ETA_P * pp0
                        ga_old = g_in * psi_old
                    eps = M.strain(ux, uy)
                    ep, ep33, eq = M.return_map(eps, self.ep, self.ep33, self.eq)
                    psi_e, psi_p = M.energies(eps, ep, ep33, eq)
                    psi = psi_e + core.ETA_P * psi_p
                    ga = g_in * psi
                    if k == 1:
                        alpha = ga
                        abar = self.abar + (alpha - self.aprev).clamp_min(0.0)
                        f = core.fatigue_f(abar)
                        Hk = torch.maximum(self.H, psi)
                    else:
                        Hk = torch.maximum(Hk if self.hist_rule == "stagger" else self.H, psi)
                    s_old = self.s.clone()
                    a_max = float(ga.max())
                    D_eq = max(self._D_eq, float((eq - self._eq_c0).max()), 1e-2 * core.SY0 / core.E)
                    D_a = max(self._D_a, float((abar - self._abar_c0).max()), 1e-2 * core.SY0 ** 2 / (2.0 * core.E))
                    if k == 1 and self.cert != "inc":
                        err_psi = err_a = err_pz = e_eq = e_ac = 0.0 if ok else float("inf")
                    else:
                        err_psi = float(torch.linalg.norm(w * (psi - psi_old)) / (torch.linalg.norm(w * psi) + 1e-30))
                        da = ga - ga_old
                        err_a = float(da.abs().max()) / (a_max + 1e-30)
                        pz = ga >= 0.1 * a_max
                        err_pz = float(torch.linalg.norm((w * da)[pz]) / (torch.linalg.norm((w * ga)[pz]) + 1e-30))
                        e_eq = float((eq - eq_old).abs().max()) / D_eq
                        e_ac = float(da.abs().max()) / D_a
                    psi_old, ga_old, eq_old = psi, ga, eq
                e0s = self.evals[1]
                s_cap = (self.nd if self.exit_mode == "persist" else None) if getattr(self, "snet", False) else None
                if (self.skip_s_unchanged and self._H_last_s is not None
                        and bool((Hk <= self._H_last_s).all()) and bool((f >= self._f_last_s).all())):
                    s_new = s_old
                    self.s_converged = True
                    self.res_s_last = 0.0
                else:
                    s_new = self.solve_s(Hk, f, max_iter=s_cap, s_in=s_in)
                    s_called = True
                with torch.no_grad():
                    self.s.copy_(torch.clamp(torch.maximum(s_new, s_in), 0.0, 1.0))
                    err_d = float(torch.linalg.norm(self.s - s_old) / (torch.linalg.norm(self.s) + 1e-30))
                    err_dinf = float((self.s - s_old).abs().max())
                err = err_d
                if self.inc == "dpsi":
                    err = max(err_d, err_psi)
                elif self.inc == "loc":
                    err = max(err_dinf, err_a)
                elif self.inc == "hist":
                    err = max(err_dinf, max(e_eq, e_ac) * self.tau_p / self.tau_h)
                if self._trace_on:
                    self._trace_rows.append(dict(
                        cycle=len(self._stat_rows) + 1, step=self._step, V=V, k=k, ok=int(ok), res_rms=self.res_u_last,
                        res_max=getattr(self, "res_max", float("nan")), e_d=err_d, e_dinf=err_dinf, e_psi=err_psi,
                        e_a=err_a, e_pz=err_pz, evals=self.evals[0] - e0, a_max=a_max, eq_max=float(eq.max()),
                        exit="", trial_gap="", r_stored=rc[0] if k == 1 else "", r0=min(rc) if k == 1 else "",
                        cand=rc.index(min(rc)) if k == 1 else "", ncand=ncand if k == 1 else "",
                        e_eq=e_eq, e_ac=e_ac, D_eq=D_eq,
                        res_s=self.res_s_last, evals_s=self.evals[1] - e0s, s_ok=int(getattr(self, "s_converged", True))))
                if self.kmax == 1:
                    how = "cert"
                    break
                if self.exit_mode == "plain":
                    if err <= self.tau_s:
                        how = "cert"
                        break
                    continue
                small = err < self.tau_p
                small_run = small_run + 1 if small else 0
                if self.cert == "u":
                    certified, guarded = ok, self.res_u_last <= self.tau_g
                elif getattr(self, "snet", False) and self.d_cert == "proj":
                    certified, guarded = bool(self.s_converged), self.res_s_last <= self.tau_g
                else:
                    certified, guarded = True, True
                if small and certified:
                    how = "cert"
                    break
                if small_run >= self.q and guarded:
                    how = "persist"
                    break
            self._log_step(k, how, self.res_u_last, not ok)
            if self._trace_on:
                self._trace_rows[-1].update(exit=how, trial_gap=float((ga - alpha).abs().max()) / (a_max + 1e-30))
            self._step += 1
            with torch.no_grad():
                self.u.copy_(torch.stack([ux, uy], 1))
                self.ep.copy_(ep)
                self.ep33.copy_(ep33)
                self.eq.copy_(eq)
                self.H.copy_(Hk)
                self.abar.copy_(abar)
                self.aprev.copy_(alpha)
                if self.skip_s_unchanged and s_called:
                    self._H_last_s = Hk.clone()
                    self._f_last_s = f.clone()
                self._dump_step(self.eq, self.abar, self.H, self.s, eps)
            return how != "cap" if self.cert == "inc" else ok

        def tip(self):
            self._log_flush()
            self._snap_maybe(len(self._stat_rows))
            self._dump_cycle()
            with torch.no_grad():
                self._D_eq = float((self.eq - self._eq_c0).max())
                self._D_a = float((self.abar - self._abar_c0).max())
                self._eq_c0, self._abar_c0 = self.eq.clone(), self.abar.clone()
            return super().tip()

    return StagDEM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solver", required=True, choices=("fe", "gkan"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--kind", default="sent", choices=("sent", "dent", "tpb"))
    ap.add_argument("--umax", type=float, default=1e-3)
    ap.add_argument("--mesh", default="data/meshes_epf/sent_h010.msh")
    ap.add_argument("--cycles", type=int, default=800)
    ap.add_argument("--stop-da", type=float, default=0.41)
    ap.add_argument("--kmax", type=int, default=80)
    ap.add_argument("--exit", default="persist", choices=("plain", "persist"))
    ap.add_argument("--tau-s", type=float, default=1e-4)
    ap.add_argument("--tau-p", type=float, default=1e-3)
    ap.add_argument("--q", type=int, default=3)
    ap.add_argument("--tau-g", type=float, default=3e-2)
    ap.add_argument("--nu", type=int, default=125)
    ap.add_argument("--cert", default="none", choices=("none", "u", "inc"))
    ap.add_argument("--tau-h", type=float, default=1e-2)
    ap.add_argument("--inc", default="d", choices=("d", "dpsi", "loc", "hist"),
                    help="stagger increment: damage only (elastic rule), damage and driving energy, or both in the max norm")
    ap.add_argument("--nu-init", type=int, default=0)
    ap.add_argument("--n-init", type=int, default=1, help="cycles solved with the budget nu_init at every load step")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--ckpt-every", type=int, default=25)
    ap.add_argument("--transfer", action="store_true",
                    help="starting fields of a load step also from the change found at the previous load level")
    ap.add_argument("--pfeat", action="store_true", help="accumulated plastic strain as a second state feature of the network")
    ap.add_argument("--snet", action="store_true", help="use GKAN damage network (elastic port) instead of nodal damage")
    ap.add_argument("--nd", type=int, default=19, help="damage network L-BFGS cap per stagger iterate")
    ap.add_argument("--nd-init", type=int, default=1500, help="damage network initial solve L-BFGS cap")
    ap.add_argument("--d-cert", default="proj", choices=("none", "proj"), help="damage network projected-residual cert/guard")
    ap.add_argument("--cold-early-stop", action="store_true",
                    help="allow residual early stop (tol_u) on cold k=1 solves (first n_init cycles) even with --cert inc")
    ap.add_argument("--skip-s-unchanged", action="store_true",
                    help="skip solve_s when H^(k) <= H_last_s and f >= f_last_s everywhere")
    ap.add_argument("--cset", action="store_true", help="FE: enforce crack-set Dirichlet BC s=1 for s_in>=0.999 (matching elastic FE and snet)")
    ap.add_argument("--init-fe", default="", help="state_c<N>.pt of the FE solver: continue from this state")
    ap.add_argument("--init-dem", default="", help="FE: ckpt.pt of a network run: continue from its state")
    ap.add_argument("--dump-at", default="", help="FE: cycles after which the state and the level fields are saved")
    ap.add_argument("--dump-steps", type=int, default=0, help="cycles whose fields are saved after every load step")
    ap.add_argument("--snap-cycles", default="", help="comma-separated cycle numbers to save snap_c<N>.npz (s, eq, abar, H)")
    ap.add_argument("--no-kan", action="store_true", help="use Graph-MLP instead of GKAN for both displacement and damage networks")
    ap.add_argument("--neurons", type=int, default=32, help="hidden width of displacement and damage networks (default 32)")
    ap.add_argument("--history-rule", default="stagger", choices=("stagger", "step"))
    ap.add_argument("--tol-u", type=float, default=3e-3)
    ap.add_argument("--tol-s", type=float, default=1e-4)
    ap.add_argument("--u-max-iter", type=int, default=3000)
    ap.add_argument("--net-dtype", default="float64")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    log = lambda s: print(s, flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "config.json").write_text(json.dumps(vars(a), indent=1))
    geom.configure(a.kind, a.umax)
    snap_cycles = [int(c) for c in a.snap_cycles.split(",") if c.strip()]
    if a.solver == "fe":
        if a.kind == "sent":
            from epf.fe_direct import FEDirect as base
        else:
            base = geom.make_fecpu_class()
        fe = make_fe(base)(a.mesh)
        if a.init_dem and not (Path(a.out) / "ckpt.pt").exists():
            fe.init_from_dem(a.init_dem, a.out)
        fe.configure_stagger(a.out, kmax=a.kmax, tau_s=a.tau_s, hist_rule=a.history_rule,
                             dump_at=[int(c) for c in a.dump_at.split(",") if c], dump_steps=a.dump_steps, cset=a.cset,
                             snap_cycles=snap_cycles)
        fe.run(a.out, cycles=a.cycles, stop_da=a.stop_da, log=log, ckpt_every=a.ckpt_every)
        fe._log_write()
        return
    if a.kind == "sent":
        from epf.gkan_epf import GKANEPF as base
    else:
        base = geom.make_gkan_class()
    sol = make_dem(base)(a.mesh, res_mode="rms", net_dtype=a.net_dtype, seed=a.seed, device=a.device,
                         tol_u=a.tol_u, tol_s=a.tol_s, u_max_iter=a.u_max_iter, s_max_iter=2000, compile=not a.no_compile,
                         kan=not a.no_kan, neurons=a.neurons, state_feats=2 if a.pfeat else 1, snet=a.snet, nd_init=a.nd_init)
    sol.jacobi_s = True
    if a.init_fe and not (Path(a.out) / "ckpt.pt").exists():
        sol.init_from_fe(a.init_fe, a.out)
    sol.configure_stagger(a.out, kmax=a.kmax, exit_mode=a.exit, tau_s=a.tau_s, tau_p=a.tau_p, q=a.q, tau_g=a.tau_g,
                          nu=a.nu, cert=a.cert, hist_rule=a.history_rule, inc=a.inc, resume=not a.no_resume,
                          nu_init=a.nu_init, trace=a.trace, transfer=a.transfer, dump_steps=a.dump_steps, tau_h=a.tau_h,
                          n_init=a.n_init, nd=a.nd, d_cert=a.d_cert,
                          cold_early_stop=a.cold_early_stop, skip_s_unchanged=a.skip_s_unchanged, snap_cycles=snap_cycles)
    log(f"GKAN parameters: u={sol.n_params} s={sol.n_params_s}")
    rows, summ = sol.run(a.out, cycles=a.cycles, stop_da=a.stop_da, resume=not a.no_resume, log=log,
                         ckpt_every=a.ckpt_every)
    sol._log_write()
    log(json.dumps(summ))


if __name__ == "__main__":
    main()

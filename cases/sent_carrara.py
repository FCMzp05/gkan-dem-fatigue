from __future__ import annotations

import argparse
import csv
import dataclasses
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cyc import fem_p1 as fe
from cyc.carrara import CRACK_SET, Discrete, FatigueState, Golahmar

A0, DU = 0.5, 4.0e-3
AMP = 0.5 * DU


def cyclic_displacement(k, n, amp=AMP):
    phase = k / n
    if phase <= 0.25:
        return 4 * amp * phase
    if phase <= 0.75:
        return 2 * amp - 4 * amp * phase
    return -4 * amp + 4 * amp * phase


def load_mesh(name, prefix="sent"):

    nodes, tris, _ = fe.read_gmsh2(str(ROOT / "data" / "meshes" / f"{prefix}_{name}.msh"))
    used = np.unique(tris)
    remap = -np.ones(len(nodes), dtype=np.int64)
    remap[used] = np.arange(len(used))
    nodes, tris = nodes[used], remap[tris]
    p = nodes[tris]
    neg = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]) < 0
    tris[neg] = tris[neg][:, [0, 2, 1]]
    return nodes, tris


class Case:
    PREFIX = "sent"
    A0 = A0
    AMP = AMP
    HALVE_ON_SYM = True
    TIP_BACK = 0.02
    TIP = None
    CRACK_MEASURE = "x"
    FORCE = False
    HALF_MODEL = None
    ARG_DEFAULTS = {}
    MAT_OVERRIDES = {}
    EIGENSTRAIN = None

    @staticmethod
    def material():
        return Golahmar()

    def __init__(self, mesh, device):

        nodes, tris = load_mesh(mesh, self.PREFIX) if isinstance(mesh, str) else mesh
        self.mesh = fe.build_mesh(nodes, tris, device)
        self.mat = dataclasses.replace(self.material(), **self.MAT_OVERRIDES)
        self.D = Discrete(self.mesh, self.mat)
        if self.EIGENSTRAIN is not None:
            xc = self.mesh.t["nodes"][self.D.T].mean(1).cpu().numpy()
            self.D.set_eigenstrain(*self.EIGENSTRAIN(xc[:, 0], xc[:, 1]))
        self.lift_u = None
        self.boundary(nodes)
        if self.lift_u is None:
            self.lift_u = np.zeros(len(nodes))
        self.band = np.abs(nodes[:, 1]) <= 3 * self.mat.l0

    def boundary(self, nodes):
        y = nodes[:, 1]
        bottom = np.flatnonzero(np.abs(y - y.min()) < 1e-12)
        top = np.flatnonzero(np.abs(y - y.max()) < 1e-12)
        n = len(nodes)
        self.fixed_v = np.zeros(n, bool)
        self.fixed_v[bottom] = self.fixed_v[top] = True
        self.fixed_u = np.zeros(n, bool)
        self.fixed_u[bottom[np.argmax(nodes[bottom, 0])]] = True
        self.top = top
        x, y = nodes[:, 0], nodes[:, 1]
        self.height = float(y.max() - y.min())
        self.lift_v = (y - y.min()) / self.height

    def crack_extension(self, d):
        if self.CRACK_MEASURE == "dist":
            p = np.asarray(self.mesh.nodes.cpu() if hasattr(self.mesh.nodes, "cpu") else self.mesh.nodes)
            tx, ty = self.TIP or (self.A0, 0.0)
            r = np.hypot(p[:, 0] - tx, p[:, 1] - ty)[d >= CRACK_SET]
            return float(r.max()) if len(r) else 0.0
        mask = self.band & (d >= CRACK_SET)
        tip = max(self.A0, float(self.mesh.nodes[mask, 0].max()) if mask.any() else self.A0)
        return tip - self.A0


class Direct:
    def __init__(self, C, max_switch=1):
        from cyc.direct_carrara import DirectSolver
        self.C, self.ds = C, DirectSolver(C.D, C.fixed_u, C.fixed_v)
        self.w = np.zeros(2 * C.mesh.n_nodes)
        self.w_sign = {}
        self.evals = [0, 0]
        self.max_switch = max_switch

    def solve_u(self, d, amp, stag_err=None):
        C, n = self.C, self.C.mesh.n_nodes
        wbc = np.zeros(2 * n)
        wbc[:n][C.fixed_u] = amp * C.lift_u[C.fixed_u]
        wbc[n:][C.fixed_v] = amp * C.lift_v[C.fixed_v]
        s = 1 if amp > 0 else -1
        w0 = self.w
        if C.mat.split != "amor" and s in self.w_sign:
            w0 = self.w_sign[s][0] * (amp / self.w_sign[s][1])
        self.w = self.ds.solve_u(C.D.gcell(d).cpu().numpy(), w0, wbc, self.max_switch)
        self.w_sign[s] = (self.w, amp)
        self.evals[0] += self.ds.switch_iters
        t = lambda a: torch.as_tensor(a, device=d.device)
        return t(self.w[:n]), t(self.w[n:])

    def solve_d(self, H, f, fixed, d_step, stag_err=None):
        self.evals[1] += 1
        d = self.ds.solve_d(H.cpu().numpy(), f.cpu().numpy(), fixed.cpu().numpy())
        return torch.as_tensor(d, device=d_step.device)


class Hybrid:


    def __init__(self, C, cfg):
        from cyc.dem_carrara import DEM
        from cyc.direct_carrara import DirectSolver
        self.dem = DEM(C, cfg)
        self.ds = DirectSolver(C.D, C.fixed_u, C.fixed_v)
        self.d_converged = True

    @property
    def evals(self):
        return self.dem.evals

    def solve_u(self, d, amp, stag_err=None):
        return self.dem.solve_u(d, amp, stag_err)

    def solve_d(self, H, f, fixed, d_step, stag_err=None):
        self.dem.evals[1] += 1
        d = self.ds.solve_d(H.cpu().numpy(), f.cpu().numpy(), fixed.cpu().numpy())
        return torch.as_tensor(d, device=d_step.device)

    def load_from(self, other):
        self.dem.load_from(other.dem)

    def snapshot(self):
        return self.dem.snapshot()

    def restore(self, snap):
        self.dem.restore(snap)


def main(Case=Case):
    A0, AMP = Case.A0, Case.AMP
    p = argparse.ArgumentParser()
    p.add_argument("--solver", choices=["direct", "dem", "hybrid"], default="direct")
    p.add_argument("--schedule", choices=["full", "peak"], default="full")
    p.add_argument("--mesh", default="opt", help="data/meshes/sent_<mesh>.msh")
    p.add_argument("--cycles", type=int, default=420)
    p.add_argument("--steps-per-cycle", type=int, default=20)
    p.add_argument("--max-stagger", type=int, default=80)
    p.add_argument("--stagger-tol", type=float, default=1e-6)
    p.add_argument("--stagger-persist", type=int, default=0,
                   help="> 0: CTAM persist exit when err < stagger-persist-tol for q consecutive iterates and projected d residual <= stagger-guard")
    p.add_argument("--stagger-persist-tol", type=float, default=1e-3)
    p.add_argument("--stagger-guard", type=float, default=0.06)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="")
    p.add_argument("--stop-da", type=float, default=0.49)
    p.add_argument("--print-every", type=int, default=10)
    p.add_argument("--debug-d", action="store_true", help="compare each DEM phase field with the direct one")
    p.add_argument("--history", choices=["stagger", "step"], default="stagger",
                   help="H = max over stagger iterates (reference) or max(H_n, psi+ of the current iterate)")
    p.add_argument("--amr", action="store_true", help="start from sent_<base-mesh>.msh and bisect ahead of the tip")
    p.add_argument("--base-mesh", default="amr_base",
                   help="AMR base mesh; a mesh with y >= 0 (half_amr_base) is the upper half with v = 0 on the ligament")
    p.add_argument("--amr-ahead", type=float, default=0.04, help="refine when the tip is this close to the front")
    p.add_argument("--amr-step", type=float, default=0.05, help="front moves to tip + ahead + step")
    p.add_argument("--amr-h", type=float, default=0.00065, help="target sqrt(2 area) for |y| <= amr-fine")
    p.add_argument("--amr-fine", type=float, default=0.008, help="half width of the band refined to amr-h")
    p.add_argument("--amr-band", type=float, default=0.024, help="half width of the band refined to 2 amr-h")
    p.add_argument("--amr-mode", choices=["band", "damage"], default="band",
                   help="band: straight band along y = 0 ahead of the tip; damage: every element within amr-ahead "
                        "of a node with d >= 0.5 (and within amr-radius of the initial tip), for curved paths")
    p.add_argument("--amr-radius", type=float, default=0.03, help="damage mode: refined disk around the initial tip")
    p.add_argument("--load-ratio", type=int, default=-1, choices=[-1, 0],
                   help="peak schedule: R = -1 (reference) or R = 0 (no compressive half cycle)")
    p.add_argument("--max-switch", type=int, default=1,
                   help="direct u solve: tension/compression switch iterations per solve (1 = reference)")
    p.add_argument("--init-state", default="", help="final_state.npz of an earlier run (nodes, tris, d, abar, H)")
    p.add_argument("--theta-file", default="", help="JSON sent-theta-v1: x-bin sigma_yy amplitudes [MPa], converted by eps*=-S:sigma")
    p.add_argument("--checkpoint-every", type=int, default=0, help="DEM: save full cycle/optimizer state every n cycles; keep latest3")
    p.add_argument("--resume-checkpoint", default="", help="DEM: resume full cycle/optimizer state; cycles remains the original total budget")
    p.add_argument("--start-cycle", type=int, default=0, help="cycle number of --init-state")
    p.add_argument("--amr-front", type=float, default=0.0, help="refinement front of --init-state")
    p.add_argument("--amp", type=float, default=AMP, help="peak displacement of the loaded boundary (full model)")
    p.add_argument("--amp-min", type=float, default=None,
                   help="peak schedule with --load-ratio -1: the negative peak (default -amp); a positive value "
                        "cycles between amp-min and amp without passing zero (R = amp-min / amp > 0)")
    p.add_argument("--split", choices=["amor", "spectral", "iso", "notension"], default=None,
                   help="tension/compression split (default: the case material, amor)")
    p.add_argument("--alpha-kind", choices=["g_psi0", "psi_plus"], default=None,
                   help="fatigue variable: g psi_0 (Golahmar 2022) or g psi+ (Carrara 2020)")
    p.add_argument("--fatigue-fn", choices=["asymptotic", "log"], default=None, help="Carrara Eq. 37 or Eq. 38")
    p.add_argument("--kappa-f", type=float, default=None, help="slope kappa of the logarithmic f (Eq. 38)")
    p.add_argument("--l0", type=float, default=None, help="override the material length scale")
    p.add_argument("--alpha-T", type=float, default=None, help="override the fatigue threshold")
    p.add_argument("--walker-exp", type=float, default=0.0,
                   help="> 0: Zhou et al. (2027) fatigue increment alpha_max (1 - R_eff)^w with w = gamma m; the cycle "
                        "is solved at the peak only, R = amp-min / amp, R_eff from the local strains (Eqs. 23-24)")
    p.add_argument("--alpha-e", type=float, default=None,
                   help="endurance level: alpha_bar accumulates only <alpha - max(alpha_prev, alpha_e)>")
    p.add_argument("--blocks", default="",
                   help="comma-separated peak displacements (full model) applied in blocks of --block-len cycles, "
                        "repeated (Carrara 2020 Fig. 7); overrides --amp")
    p.add_argument("--block-len", type=int, default=5)
    p.add_argument("--v-ref", type=float, default=0.1, help="force control: displacement of the unit solve")
    p.add_argument("--save-every", type=int, default=10,
                   help="write state_<cycle>.npz every n cycles and for cycles 1-5 (mesh, d, H, alpha_bar, peak u, v "
                        "and stress); 0 = off")
    from cyc.dem_carrara import DEMConfig
    for k, v in DEMConfig().__dict__.items():
        t = (lambda s: s.lower() in ("1", "true", "yes")) if isinstance(v, bool) else type(v)
        p.add_argument("--" + k.replace("_", "-"), type=t, default=v)
    p.set_defaults(**Case.ARG_DEFAULTS)
    a = p.parse_args()
    AMP = a.amp
    Case.V_REF = a.v_ref
    Case.MAT_OVERRIDES = {k: getattr(a, k) for k in ("split", "alpha_kind", "fatigue_fn", "kappa_f", "l0", "alpha_T",
                                                  "alpha_e")
                          if getattr(a, k) is not None}
    theta_metadata=None
    if a.theta_file:
        from cyc.sent_input import theta_input
        if Case.EIGENSTRAIN is not None:raise ValueError('Do not combine --theta-file with an existing case eigenstrain source')
        function,theta_metadata=theta_input(ROOT/a.theta_file,dataclasses.replace(Case.material(),**Case.MAT_OVERRIDES))
        Case.EIGENSTRAIN=staticmethod(function)
    if (a.checkpoint_every or a.resume_checkpoint) and a.solver!='dem':
        raise ValueError('Full cycle checkpoints currently support --solver dem')
    if a.resume_checkpoint and a.init_state:raise ValueError('Use one restart source')
    resume=torch.load(ROOT/a.resume_checkpoint,map_location='cpu',weights_only=False) if a.resume_checkpoint else None
    if resume is not None:
        ignored={'resume_checkpoint','out','print_every','save_every','checkpoint_every'}
        for key,value in vars(a).items():
            if key not in ignored and value!=resume['args'].get(key):raise ValueError(f'Restart setting changed: {key}')
        if (theta_metadata or {}).get('sha256')!=resume.get('theta_sha256'):raise ValueError('Restart theta file changed')
    torch.backends.cuda.matmul.allow_tf32 = os.environ.get("CYC_TF32", "0") == "1"
    dev = torch.device(a.device)
    out = ROOT / (a.out or f"runs/sent/{a.solver}_{a.schedule}_{a.mesh}_c{a.cycles}")
    out.mkdir(parents=True, exist_ok=True)
    if theta_metadata is not None:
        (out/'theta_applied.json').write_text(json.dumps(theta_metadata,indent=2))
    if a.solver in ("dem", "hybrid"):
        from cyc.dem_carrara import DEM, DEMConfig
        cfg = DEMConfig(**{k: getattr(a, k) for k in DEMConfig().__dict__})
    if a.solver == "direct":
        make_solver = lambda C: Direct(C, a.max_switch)
    elif a.solver == "hybrid":
        make_solver = lambda C: Hybrid(C, cfg)
    else:
        make_solver = lambda C: DEM(C, cfg)
    init = resume if resume is not None else np.load(ROOT / a.init_state) if a.init_state else None
    if a.amr:
        from cyc.amr import band_refinement, init_refinement_edge, interp_nodal, refine_zone
        tip = Case.TIP or (A0, 0.0)
        disk = lambda c: np.hypot(c[:, 0] - tip[0], c[:, 1] - tip[1]) <= a.amr_radius
        if a.amr_mode == "band":
            zone = lambda fr: band_refinement(A0, Case.TIP_BACK, fr, a.amr_band, a.amr_fine, a.amr_h)[0]
            h_amr = band_refinement(A0, Case.TIP_BACK, A0, a.amr_band, a.amr_fine, a.amr_h)[1]
        else:
            zone = lambda fr: disk
            h_amr = a.amr_h
        if init is not None:
            nodes, tris = init["nodes"], init["tris"]
            front = resume['front'] if resume is not None else a.amr_front
        else:
            nodes, tris = load_mesh(a.base_mesh, Case.PREFIX)
            tris = init_refinement_edge(nodes, tris)
            front = A0 + a.amr_ahead + a.amr_step
            nodes, tris, _, _ = refine_zone(nodes, tris, zone(front), h_amr)
        C = Case((nodes, tris), dev)
    elif init is not None:
        C = Case((init["nodes"], init["tris"]), dev)
    else:
        C = Case(a.mesh, dev)
    m, D = C.mesh, C.D
    half = Case.HALF_MODEL if Case.HALF_MODEL is not None else float(m.nodes[:, 1].min()) >= -1e-12
    sym = 2.0 if half else 1.0
    print(f"nodes={m.n_nodes} elems={m.n_elems} solver={a.solver} schedule={a.schedule} device={dev}"
          f"{' half model' if sym > 1 else ''}", flush=True)
    S = make_solver(C)
    if resume is not None:
        from cyc.sent_input import restore_solver
        restored=restore_solver(S,resume['solver'])
        (out/'resume_restore_audit.json').write_text(json.dumps(restored,indent=2))
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))

    FatigueState.walker = (a.walker_exp, (a.amp_min or 0.0) / AMP) if a.walker_exp > 0 else None
    st = FatigueState(D)
    kw = dict(dtype=torch.float64, device=dev)
    d = torch.zeros(m.n_nodes, **kw)
    if init is not None:
        d = torch.as_tensor(init["d"], **kw)
        st.H, st.abar = torch.as_tensor(init["H"], **kw), torch.as_tensor(init["abar"], **kw)
        if resume is not None:st.alpha=torch.as_tensor(resume['alpha'],**kw)
    fixed0 = torch.zeros(m.n_nodes, dtype=torch.bool, device=dev)

    def remesh(inside):

        nonlocal nodes, tris, C, m, D, S, st, d, fixed0
        nodes2, tris2, par, mids = refine_zone(nodes, tris, inside, h_amr)
        if not mids:
            return
        C2 = Case((nodes2, tris2), dev)
        st2 = FatigueState(C2.D)
        for k in ("H", "alpha", "abar"):
            setattr(st2, k, getattr(st, k)[torch.as_tensor(par, device=dev)])
        d = torch.as_tensor(interp_nodal(d.cpu().numpy(), mids), device=dev)
        if a.solver == "direct":
            S2 = make_solver(C2)
            n = m.n_nodes
            iw = lambda w: np.concatenate([interp_nodal(w[:n], mids), interp_nodal(w[n:], mids)])
            S2.w = iw(S.w)
            S2.w_sign = {k: (iw(w), am) for k, (w, am) in S.w_sign.items()}
            S2.evals = S.evals
        else:
            snap, S = S.snapshot(), None
            torch._dynamo.reset()
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            S2 = make_solver(C2)
            S2.restore(snap)
        nodes, tris, C, m, D, S, st = nodes2, tris2, C2, C2.mesh, C2.D, S2, st2
        fixed0 = torch.zeros(m.n_nodes, dtype=torch.bool, device=dev)
    def cycle_amps(A):
        if a.walker_exp > 0:
            return [A / sym] if Case.HALVE_ON_SYM else [A]
        if a.schedule == "full":
            amps = [cyclic_displacement(k, a.steps_per_cycle, A) for k in range(1, a.steps_per_cycle + 1)]
        elif a.amp_min is not None and a.amp_min > 0:
            amps = [a.amp_min * A / AMP, A]
        elif a.load_ratio == 0:
            amps = [A, 0.0]
        else:
            amps = [A, 0.0, a.amp_min if a.amp_min is not None else -A, 0.0]
        return [x / sym for x in amps] if Case.HALVE_ON_SYM else amps
    blocks = [float(x) for x in a.blocks.split(",")] if a.blocks else [AMP]
    amp_of = lambda cyc: blocks[((cyc - 1) // a.block_len) % len(blocks)] if a.blocks else AMP
    load_disp = [0.0]

    def solve_u(d, amp, err=None):

        if not Case.FORCE:
            return S.solve_u(d, amp, err)
        if D.eps0 is not None and a.solver == "direct":
            return solve_u_eigen(d, amp, err)
        if D.eps0 is not None:
            u, v = S.solve_u(d, amp, err)
            load_disp[0] = getattr(S, "dem", S).last_pin
            return u, v
        ref = a.v_ref if amp > 0 else -a.v_ref
        u, v = S.solve_u(d, ref, err)
        s = amp * ref / (2 * float(D.elastic(u, v, D.gcell(d))))
        load_disp[0] = s * ref
        return s * u, s * v

    last_disp = {}

    def reaction(u, v, d):

        vv = v.detach().double().requires_grad_(True)
        (g,) = torch.autograd.grad(D.elastic(u.detach().double(), vv, D.gcell(d)), [vv])
        return float(g[torch.as_tensor(C.top, device=g.device)].sum())

    def solve_u_eigen(d, amp, err):

        x1 = last_disp.get(amp, a.v_ref if amp > 0 else -a.v_ref)
        u, v = S.solve_u(d, x1, err)
        r1 = reaction(u, v, d)
        x0, r0 = x1, r1
        x1 = x1 * (1 + 1e-2) if r1 != 0 else x1 + 1e-3
        for _ in range(30):
            u, v = S.solve_u(d, x1, err)
            r1 = reaction(u, v, d)
            if abs(r1 - amp) <= 1e-7 * abs(amp if amp else AMP):
                break
            x0, r0, x1 = x1, r1, x1 + (amp - r1) * (x1 - x0) / (r1 - r0)
        else:
            raise RuntimeError(f"force control: pin force {r1:.6e} for target {amp:.6e}")
        last_disp[amp] = load_disp[0] = x1
        return u, v

    def write_rows():
        tmp = out / "results.csv.tmp"
        with open(tmp, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        for k in range(50):
            try:
                os.replace(tmp, out / "results.csv")
                return
            except PermissionError:
                time.sleep(0.2)
        print("warning: results.csv locked, rows kept in results.csv.tmp")

    def peak_fields(u, v, amp, dd):

        eps = [e.detach().double().requires_grad_() for e in D.strains(u.double(), v.double())]
        gc = D.gcell(dd)
        pos, neg = D.split(*eps)
        sxx, syy, sxy2 = torch.autograd.grad((gc * pos + neg).sum(), eps)
        np32 = lambda t: t.detach().cpu().numpy().astype(np.float32)
        energy = float((D.A * (gc * pos + neg)).sum())
        return dict(amp=float(amp), u=np32(u), v=np32(v), sxx=np32(sxx), syy=np32(syy), sxy=np32(0.5 * sxy2),
                    reaction=amp if Case.FORCE else 2 * energy / amp)

    def save_state(path, cycle, dn, pk, dtype=np.float32):
        arrs = dict(cycle=cycle, nodes=m.nodes, tris=m.tris, d=dn.astype(dtype),
                    H=st.H.cpu().numpy().astype(dtype), abar=st.abar.cpu().numpy().astype(dtype))
        for k, fld in pk.items():
            arrs.update({f"{n}_{k}": x for n, x in fld.items()})
        np.savez_compressed(path, **arrs)

    if a.walker_exp > 0 and D.eps0 is not None and hasattr(S, "slot"):
        S.slot(cycle_amps(AMP)[0])
    peaks = {} if resume is None else {k:tuple(v.to(dev) if isinstance(v,torch.Tensor) else v for v in values) for k,values in resume['peaks'].items()}
    gamma0 = D.gamma(d) if resume is None else resume['gamma0']
    rows, t0 = ([] if resume is None else resume['rows']), time.perf_counter()
    if resume is not None:load_disp[0]=resume['load_disp']
    elapsed_before=0. if resume is None else resume['elapsed_s']
    start=a.start_cycle+1 if resume is None else resume['cycle']+1
    cycle=start-1
    if resume is not None:
        dn=d.cpu().numpy();pk=resume['peak_output']
    completed=bool(rows and rows[-1]['crack_extension_mm']>=a.stop_da)
    for cycle in range(start, start if completed else a.start_cycle + a.cycles + 1):
        tc, n_st = time.perf_counter(), 0
        ev0 = list(S.evals)
        for amp in cycle_amps(amp_of(cycle)):
            if amp == 0.0 and a.schedule == "peak":
                st.alpha = torch.zeros_like(st.alpha)
                continue
            d_step = d
            if a.walker_exp > 0 and D.eps0 is not None:
                st.eps_res = tuple(e.detach() for e in D.strains(*solve_u(d, 0.0)))
            u, v = solve_u(d, amp)
            alpha, abar = st.trial(u, v, d)
            f = st.f(abar)
            Hs = st.driving(st.H, u, v)
            small_run = 0
            for it in range(1, a.max_stagger + 1):
                d_old = d
                if it > 1:
                    u, v = solve_u(d, amp, err if it <= a.max_stagger // 2 else 0.0)
                    Hs = st.driving(Hs if a.history == "stagger" else st.H, u, v)
                fixed = fixed0 | (d >= CRACK_SET)
                d = S.solve_d(Hs, f, fixed, d_step, err if it > 1 else None)
                d = torch.maximum(d, d_step).clamp(0, 1)
                err = float(torch.linalg.norm(d - d_old) / (torch.linalg.norm(d) + 1e-30))
                if err < a.stagger_tol and getattr(S, "d_converged", True):
                    break
                if a.stagger_persist > 0:
                    small_run = small_run + 1 if err < a.stagger_persist_tol else 0
                    if small_run >= a.stagger_persist:
                        xd = d.detach().double().requires_grad_(True)
                        (gd,) = torch.autograd.grad(D.damage(xd, Hs, f), [xd])
                        proj = torch.maximum(xd - gd / D.damage_diag(Hs, f), d_step).clamp(0.0, 1.0)
                        r_proj = float(torch.where(fixed, torch.zeros_like(xd), (xd - proj).abs()).max())
                        if r_proj <= a.stagger_guard:
                            break
            n_st += it
            if a.debug_d and a.solver == "dem":
                if not hasattr(main, "ds"):
                    from cyc.direct_carrara import DirectSolver
                    main.ds = DirectSolver(D, C.fixed_u, C.fixed_v)
                fx = fixed0 | (d >= CRACK_SET)
                dref = np.maximum(main.ds.solve_d(Hs.cpu().numpy(), f.cpu().numpy(), fx.cpu().numpy()),
                                  d_step.cpu().numpy())
                dd = S.solve_d(Hs, f, fx, d_step)
                dd = torch.maximum(dd, d_step).cpu().numpy()
                k = int(np.argmax(np.abs(dd - dref)))
                print(f"   amp={amp:+.0e} stag={it} err={err:.1e} |d_dem-d_ref|max={abs(dd[k] - dref[k]):.3f} at "
                      f"{m.nodes[k].round(4)} ({dd[k]:.3f} vs {dref[k]:.3f}) tip dem={C.crack_extension(dd):.4f} "
                      f"ref={C.crack_extension(dref):.4f}", flush=True)
            st.H, st.abar, st.alpha = Hs, abar, alpha
            peaks["pos" if amp > 0 else "neg"] = (u, v, amp, d)
        dn = d.cpu().numpy()
        da = C.crack_extension(dn)
        pk = {k: peak_fields(*p) for k, p in peaks.items()}
        if a.save_every and (cycle % a.save_every == 0 or cycle <= 5):
            save_state(out / f"state_{cycle:05d}.npz", cycle, dn, pk)
        if a.amr and a.amr_mode == "band" and A0 + da + a.amr_ahead > front:
            tr = time.perf_counter()
            front = A0 + da + a.amr_ahead + a.amr_step
            remesh(zone(front))
            dn = d.cpu().numpy()
            print(f"   remesh: front={front:.3f} nodes={m.n_nodes} ({time.perf_counter() - tr:.1f}s)", flush=True)
        elif a.amr and a.amr_mode == "damage":
            from scipy.spatial import cKDTree
            crack = nodes[dn >= 0.5]
            if len(crack):
                tree = cKDTree(crack)
                p = nodes[tris]
                c = p.mean(1)
                size = np.sqrt(np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
                                      - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])))
                coarse = size > 1.01 * a.amr_h
                if coarse.any() and (tree.query(c[coarse], distance_upper_bound=0.5 * a.amr_ahead)[0] < np.inf).any():
                    tr = time.perf_counter()
                    remesh(lambda q: disk(q) | (tree.query(q, distance_upper_bound=a.amr_ahead)[0] < np.inf))
                    dn = d.cpu().numpy()
                    print(f"   remesh: damage tube, nodes={m.n_nodes} ({time.perf_counter() - tr:.1f}s)", flush=True)
        rows.append(dict(cycle=cycle, amp=amp_of(cycle), load_disp=load_disp[0],
                         reaction_pos=pk["pos"]["reaction"] if "pos" in pk else 0.0,
                         reaction_neg=pk["neg"]["reaction"] if "neg" in pk else 0.0,
                         nodes=m.n_nodes, crack_extension_mm=da, gamma_ext=sym * (D.gamma(d) - gamma0),
                         max_damage=float(dn.max()),
                         max_alpha_bar=float(st.abar.max()), stagger=n_st, evals_u=S.evals[0] - ev0[0],
                         evals_d=S.evals[1] - ev0[1], cycle_wall_s=time.perf_counter() - tc,
                         cumulative_wall_s=elapsed_before+time.perf_counter() - t0))
        if a.checkpoint_every and (cycle%a.checkpoint_every==0 or da>=a.stop_da or cycle==a.start_cycle+a.cycles):
            from cyc.sent_input import atomic_checkpoint,solver_state
            atomic_checkpoint(dict(schema='sent-cycle-v1',args=vars(a),theta_sha256=(theta_metadata or {}).get('sha256'),
                cycle=cycle,nodes=m.nodes,tris=m.tris,d=d,H=st.H,abar=st.abar,alpha=st.alpha,
                front=front if a.amr else 0.,peaks=peaks,peak_output=pk,rows=rows,gamma0=gamma0,load_disp=load_disp[0],
                elapsed_s=elapsed_before+time.perf_counter()-t0,solver=solver_state(S)),out/'checkpoint.pt')
        if cycle <= 3 or cycle % a.print_every == 0 or da >= a.stop_da:
            r = rows[-1]
            print(f"cycle={cycle:4d} da={da:.6f} dmax={r['max_damage']:.4f} abar={r['max_alpha_bar']:.3e} "
                  f"stag={n_st} evals=({r['evals_u']},{r['evals_d']}) dt={r['cycle_wall_s']:.2f}s "
                  f"t={r['cumulative_wall_s']:.1f}s" + (f" v={load_disp[0]:.4e}" if Case.FORCE else ""), flush=True)
        if cycle % a.print_every == 0:
            write_rows()
        if da >= a.stop_da:
            break
        if Case.FORCE and not (abs(load_disp[0]) < 20 * abs(rows[0]["load_disp"])):
            print(f"cycle={cycle:4d} failure: load-point displacement {load_disp[0]:.3e}", flush=True)
            break
    save_state(out / "final_state.npz", cycle, dn, pk, np.float64)
    write_rows()
    first = next((r["cycle"] for r in rows if r["crack_extension_mm"] > 0), None)
    summ = dict(solver=a.solver, schedule=a.schedule, mesh="amr" if a.amr else a.mesh, device=str(dev), nodes=m.n_nodes,
                cycles=len(rows), first_growth_cycle=first, final_da=rows[-1]["crack_extension_mm"],
                wall_s=elapsed_before+time.perf_counter() - t0, evals_u=S.evals[0], evals_d=S.evals[1])
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()

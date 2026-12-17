from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from epf import core

KIND = {"name": None}
EXTRA_FIXY = {"idx": np.zeros(0, dtype=np.int64)}
EXTRA_FIXX = {"idx": np.zeros(0, dtype=np.int64)}
TOPW = {"w": None}


def patch_bc(M):

    dev = M.mask_x.device
    ix = torch.as_tensor(EXTRA_FIXX["idx"], dtype=torch.long, device=dev)
    if len(ix):
        M.mask_x[ix] = 0.0
    if TOPW["w"] is not None and len(TOPW["w"]) == len(M.top):
        M.topw = torch.as_tensor(TOPW["w"], dtype=torch.float64, device=dev)
import os
R_HOLE, HOLE_Y, ARC = 0.125, 0.275, float(os.environ.get("CT_ARC", "10.0"))


def load_mesh_geom(path):
    import meshio
    mesh = meshio.read(str(path))
    pts = np.asarray(mesh.points[:, :2], dtype=np.float64)
    tri = np.concatenate([np.asarray(c.data, dtype=np.int64) for c in mesh.cells if c.type == "triangle"])
    used = np.unique(tri)
    remap = -np.ones(len(pts), dtype=np.int64)
    remap[used] = np.arange(len(used))
    nodes, tri = pts[used], remap[tri]
    xy = nodes[tri]
    tw = (xy[:, 1, 0] - xy[:, 0, 0]) * (xy[:, 2, 1] - xy[:, 0, 1]) - (xy[:, 2, 0] - xy[:, 0, 0]) * (xy[:, 1, 1] - xy[:, 0, 1])
    flip = tw < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    x, y = nodes[:, 0], nodes[:, 1]
    tol = 1e-6
    if KIND["name"] == "ct":
        arc = R_HOLE * np.cos(np.radians(ARC)) - 1e-9
        top = (np.abs(np.hypot(x, y - HOLE_Y) - R_HOLE) < tol) & (y - HOLE_Y >= arc)
        bot = (np.abs(np.hypot(x, y + HOLE_Y) - R_HOLE) < tol) & (-HOLE_Y - y >= arc)
        fixy = np.zeros(len(x), bool)
    elif KIND["name"] == "ct2":
        ru, rl = np.hypot(x, y - HOLE_Y), np.hypot(x, y + HOLE_Y)
        thu = np.degrees(np.arctan2(np.abs(x), y - HOLE_Y))
        thl = np.degrees(np.arctan2(np.abs(x), -(y + HOLE_Y)))
        up = (np.abs(ru - R_HOLE) < tol) & (y - HOLE_Y > 0) & (thu <= ARC + 1e-9)
        lo = (np.abs(rl - R_HOLE) < tol) & (y + HOLE_Y < 0) & (thl <= ARC + 1e-9)
        top = up | lo
        bot = np.zeros(len(x), bool)
        idx = np.flatnonzero(top)
        w = np.where(up[idx], 1.0, -1.0) * np.cos(0.5 * np.pi * np.where(up[idx], thu[idx], thl[idx]) / ARC)
        if os.environ.get("CT_UNIFORM", "0") == "1":
            assert ARC >= 180.0
            w = np.where(up[idx], 1.0, -1.0)
        TOPW["w"] = w
        EXTRA_FIXX["idx"] = idx
        fixy = np.zeros(len(x), bool)
    elif KIND["name"] == "tpb":
        top = (np.abs(y) < tol) & (np.abs(x) <= 0.025 + 1e-9)
        bot = (np.abs(y - 1.0) < tol) & (np.abs(x + 2.25) <= 0.025 + 1e-9)
        fixy = (np.abs(y - 1.0) < tol) & (np.abs(x - 2.25) <= 0.025 + 1e-9)
    else:
        raise ValueError("geom.configure(kind, umax) first")
    assert top.sum() >= 3 and (bot.sum() >= 3 or KIND["name"] == "ct2"), (top.sum(), bot.sum())
    EXTRA_FIXY["idx"] = np.flatnonzero(fixy)
    return nodes, tri, np.flatnonzero(bot), np.flatnonzero(top)


def configure(kind, umax, elastic=False):
    KIND["name"] = kind
    if kind not in ("sent", "dent"):
        core.load_mesh = load_mesh_geom
    core.UMAX = umax
    core.HEIGHT = 1.0
    if elastic:
        core.SY0 = 1.0e9


def crack_length(model, s):

    se = s[model.T]
    K = model.Me / (2.0 * core.L0) + 0.5 * core.L0 * model.Kg
    return float(torch.einsum("ei,eij,ej->", se, K, se))


A0_DENT = 0.3


def tip_geom(model):

    if KIND["name"] in ("ct", "ct2"):
        s = model.s.detach().cpu().numpy()
        x, y = model.M.nodes_np[:, 0], model.M.nodes_np[:, 1]
        m = (np.abs(y) <= 3 * core.L0) & (s >= 0.95)
        return max(core.A0, float(x[m].max()) if m.any() else core.A0)
    G = crack_length(model.M, model.s)
    if KIND["name"] == "dent":
        return core.A0 + 0.5 * G
    return core.A0 + G


class GeomDEM(core.EPF):
    def __init__(self, mesh_path, **kw):
        super().__init__(mesh_path, **kw)
        patch_bc(self.M)
        idx = torch.as_tensor(EXTRA_FIXY["idx"], dtype=torch.long, device=self.M.dev)
        if len(idx):
            self.M.mask_y[idx] = 0.0

    def tip(self):
        if KIND["name"] == "sent":
            return super().tip()
        return tip_geom(self)


def make_gkan_class():
    from epf.gkan_epf import GKANEPF

    class GeomGKAN(GKANEPF):
        def _patch_bc(self):
            patch_bc(self.M)
            idx = torch.as_tensor(EXTRA_FIXY["idx"], dtype=torch.long, device=self.M.dev)
            if len(idx):
                self.M.mask_y[idx] = 0.0

        def _bc_feat(self, xn):
            M = self.M
            is_top = torch.zeros(M.n, dtype=torch.float64, device=M.dev)
            is_top[M.top] = 1.0
            return torch.cat([xn, (M.mask_x == 0).double()[:, None], (M.mask_y == 0).double()[:, None], is_top[:, None]], 1)

        def tip(self):
            if KIND["name"] == "sent":
                return super().tip()
            return tip_geom(self)

    return GeomGKAN


def make_fe_class():
    from epf.fe_gpu import FEGPU

    class GeomFE(FEGPU):
        def __init__(self, mesh_path, **kw):
            super().__init__(mesh_path, **kw)
            patch_bc(self.M)
            idx = torch.as_tensor(EXTRA_FIXY["idx"], dtype=torch.long, device=self.M.dev)
            if len(idx):
                self.M.mask_y[idx] = 0.0
            self.setup_dofs()
            self.force = os.environ.get("CT_FORCE", "0") == "1"
            self.outdir = None
            self.kpin = None
            self.peaklog = []
            if self.force:
                _, _, P0 = self._pin_solve(core.UMAX)
                self.Pmax = P0 * float(os.environ.get("CT_FORCE_SCALE", "1.0"))
                print(f"force control: Pmax = {self.Pmax:.6e}  (reaction of the intact specimen at UMAX, scale "
                      f"{os.environ.get('CT_FORCE_SCALE', '1.0')})", flush=True)

        def _pin_solve(self, Vp):
            ux, uy = self.solve_u(Vp, self.ux, self.uy)
            P = float((self.R_last[self.top_dofs] * self.M.topw).sum())
            return ux, uy, P

        def substep(self, Vload):
            if not self.force:
                return super().substep(Vload)
            Pt = self.Pmax * Vload / core.UMAX
            tolP = 1e-7 * self.Pmax
            V0 = Pt / self.kpin if self.kpin else Vload
            ux, uy, P0 = self._pin_solve(V0)
            k = self.kpin if self.kpin else (P0 / V0 if abs(V0) > 0 else 1.0)
            lo = hi = None
            cur = (V0, P0 - Pt, ux, uy)
            for _ in range(40):
                if abs(cur[1]) < tolP:
                    break
                if cur[1] < 0:
                    lo = cur
                else:
                    hi = cur
                Vn = cur[0] - cur[1] / k
                if lo is not None and hi is not None:
                    if not (min(lo[0], hi[0]) < Vn < max(lo[0], hi[0])):
                        Vn = 0.5 * (lo[0] + hi[0])
                ux1, uy1, P1 = self._pin_solve(Vn)
                new = (Vn, P1 - Pt, ux1, uy1)
                if Vn != cur[0] and P1 - Pt != cur[1]:
                    kn = (new[1] - cur[1]) / (Vn - cur[0])
                    if kn > 0:
                        k = kn
                cur = new
            else:
                print(f"warning: pin-force iteration not converged (P-Pt={cur[1]:.4e}, target {Pt:.4e})", flush=True)
            V0, P0, ux, uy = cur[0], cur[1] + Pt, cur[2], cur[3]
            self.ux, self.uy = ux, uy
            if abs(V0) > 1e-12 and Pt > 0:
                self.kpin = Pt / V0
            if abs(Vload - core.UMAX) < 1e-15:
                self.peaklog.append((V0, P0))
            super().substep(V0)

        def tip(self):
            if self.force and self.outdir is not None and self.peaklog:
                with open(Path(self.outdir) / "pin_peak.csv", "w") as fh:
                    fh.write("cycle,pin_disp,pin_force\n")
                    for i, (v, p) in enumerate(self.peaklog):
                        fh.write(f"{i+1},{v:.8e},{p:.8e}\n")
            if KIND["name"] == "sent":
                return super().tip()
            return tip_geom(self)

    return GeomFE


def make_fecpu_class():
    from epf.fe_direct import FEDirect

    class GeomFECPU(FEDirect):
        def __init__(self, mesh_path, **kw):
            super().__init__(mesh_path, **kw)
            M = self.M
            idx = EXTRA_FIXY["idx"]
            if len(idx):
                M.mask_y[torch.as_tensor(idx)] = 0.0
            n = M.n
            self.fixed[2 * np.arange(n)] = M.mask_x.numpy() == 0
            self.fixed[2 * np.arange(n) + 1] = M.mask_y.numpy() == 0
            self.free = np.flatnonzero(~self.fixed)

        def tip(self):
            if KIND["name"] == "sent":
                return super().tip()
            return tip_geom(self)

    return GeomFECPU


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=("ct", "ct2", "tpb", "sent", "dent"))
    ap.add_argument("--solver", required=True, choices=("dem", "gkan", "fe", "fecpu"))
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--umax", type=float, required=True)
    ap.add_argument("--cycles", type=int, default=800)
    ap.add_argument("--stop-da", type=float, default=0.3)
    ap.add_argument("--tol-u", type=float, default=1e-2)
    ap.add_argument("--tol-s", type=float, default=1e-4)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--elastic", action="store_true")
    ap.add_argument("--neurons", type=int, default=32)
    ap.add_argument("--mpnn", type=int, default=2)
    ap.add_argument("--degree", type=int, default=3)
    ap.add_argument("--net-dtype", default="float64")
    ap.add_argument("--res-mode", default="l2", choices=["max", "l2", "rms"])
    ap.add_argument("--u-max-iter", type=int, default=3000)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--history", type=int, default=40)
    ap.add_argument("--max-backtrack", type=int, default=20)
    ap.add_argument("--rel-tol", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-kan", action="store_true")
    a = ap.parse_args()
    configure(a.kind, a.umax, a.elastic)
    log = lambda s: print(s, flush=True)
    if a.solver == "dem":
        sol = GeomDEM(a.mesh, tol_u=a.tol_u, tol_s=a.tol_s, u_max_iter=4000, s_max_iter=2000)
        sol.jacobi = sol.jacobi_s = True
        rows, summ = sol.run(a.out, cycles=a.cycles, stop_da=a.stop_da, resume=not a.no_resume, log=log)
        log(json.dumps(summ))
    elif a.solver == "gkan":
        sol = make_gkan_class()(a.mesh, neurons=a.neurons, mpnn=a.mpnn, degree=a.degree, net_dtype=a.net_dtype,
                                seed=a.seed, kan=not a.no_kan,
                                res_mode=a.res_mode, tol_u=a.tol_u, tol_s=a.tol_s, u_max_iter=a.u_max_iter, s_max_iter=2000,
                                compile=not a.no_compile, history=a.history, max_backtrack=a.max_backtrack, rel_tol=a.rel_tol)
        sol.jacobi_s = True
        log(f"GKAN parameters: {sol.n_params}")
        rows, summ = sol.run(a.out, cycles=a.cycles, stop_da=a.stop_da, resume=not a.no_resume, log=log)
        log(json.dumps(summ))
    elif a.solver == "fe":
        fe = make_fe_class()(a.mesh)
        fe.outdir = a.out
        Path(a.out).mkdir(parents=True, exist_ok=True)
        fe.run(a.out, cycles=a.cycles, stop_da=a.stop_da, log=log)
        (Path(a.out) / "phase_time.json").write_text(json.dumps(fe.tm, indent=1))
    else:
        fe = make_fecpu_class()(a.mesh)
        fe.run(a.out, cycles=a.cycles, stop_da=a.stop_da, log=log)


if __name__ == "__main__":
    main()

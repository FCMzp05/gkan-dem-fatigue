from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("FE_SOLVER", "pardiso")

import numpy as np
import torch

warnings.filterwarnings("ignore")

from cyc.gkan import GKAN, make_graph
from epf.cts_mesh import (
    DEFAULT_MESH_DIR,
    DEFAULT_REF_DIR,
    CrackSkeleton,
    NVBGrid,
    P1Mesh,
    compare_skeleton_paths,
    compile_6hole_cts,
    compute_exp_metrics,
    extract_cts_skeleton,
    json_sanitize,
    load_gmsh22_to_nvb,
    make_fixed_fine_9k8_mesh,
    nvb_mark_hcf,
    nvb_pre_refine_tip,
    save_skeleton_csv,
)
from epf.cts_xie import (
    F64,
    GH4169_MAT,
    GH4169_PF,
    INV2,
    INV6,
    SQ2,
    CTSState,
    PhaseFieldParams,
    StepReport,
    VoceAFMaterial,
    constitutive_voce_af_amor_torch,
    dual_gc_drive_and_dref_np,
    fatigue_f_torch,
    p1_moment2_torch,
    save_fields_npz,
    transfer_state_nvb,
)
from epf.optim import FusedLBFGS


def _build_gkan_graph(mesh: P1Mesh, dtype: torch.dtype, dev: torch.device):
    T = torch.tensor(mesh.sd, dtype=torch.long, device=dev)
    e = torch.cat([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]], dim=0)
    e = torch.cat([e, e.flip(1)], dim=0)
    e = torch.unique(e, dim=0)
    nodes = torch.tensor(np.column_stack([mesh.x, mesh.y]), dtype=F64, device=dev)
    ns = SimpleNamespace(n_nodes=mesh.n_nodes, t=dict(senders=e[:, 0], receivers=e[:, 1], nodes=nodes))
    return make_graph(ns, dtype)


class CTSDEMSolver:


    def __init__(
        self,
        mesh: P1Mesh,
        mat: VoceAFMaterial = GH4169_MAT,
        pf: PhaseFieldParams = GH4169_PF,
        neurons: int = 32,
        mpnn: int = 2,
        degree: int = 3,
        u_dtype: str = "float64",
        s_dtype: str = "float32",
        u_scale: float = 0.04,
        history_u: int = 30,
        history_s: int = 20,
        nu: int = 300,
        nu_init: int = 4000,
        nu_inner: int = 20,
        nu_unload: int = 100,
        nd: int = 19,
        nd_init: int = 1500,
        tol_u: float = 0.15,
        tol_u_unload: float = 0.25,
        tol_u_skip: float = 0.15,
        tol_s: float = 1.0e-4,
        rel_tol_u: float = 1e-11,
        rel_tol_s: float = 0.0,
        tau_p: float = 1.0e-3,
        tau_g: float = 0.45,
        tau_g_s: float = 0.12,
        q_persist: int = 1,
        tau_plat: float = 0.02,
        q_u: int = 2,
        kmax: int = 40,
        check_every: int = 10,
        rmap_newton: int = 4,
        seed: int = 0,
        compile_net: bool = True,
        device: str = "cuda",
    ):
        torch.manual_seed(seed)
        self.dev = torch.device(device)
        self.mat = mat
        self.pf = pf
        self.u_dtype_str = u_dtype
        self.s_dtype_str = s_dtype
        self.sdt = torch.float32 if s_dtype == "float32" else torch.float64
        self.udt = torch.float32 if u_dtype == "float32" else torch.float64
        self.name = f"dem_u{'32' if self.udt == torch.float32 else '64'}s{'32' if self.sdt == torch.float32 else '64'}"

        self.U0 = float(u_scale)
        self.history_u = int(history_u)
        self.history_s = int(history_s)
        self.nu = int(nu)
        self.nu_init = int(nu_init)
        self.nu_inner = int(nu_inner)
        self.nu_unload = int(nu_unload)
        self.nd = int(nd)
        self.nd_init = int(nd_init)
        self.tol_u = float(tol_u)
        self.tol_u_unload = float(tol_u_unload)
        self.tol_u_skip = float(tol_u_skip)
        self.tol_s = float(tol_s)
        self.rel_tol_u = float(rel_tol_u)
        self.rel_tol_s = float(rel_tol_s)
        self.tau_p = float(tau_p)
        self.tau_g = float(tau_g)
        self.tau_g_s = float(tau_g_s)
        self.q_persist = int(q_persist)
        self.tau_plat = float(tau_plat)
        self.q_u = int(q_u)
        self.kmax = int(kmax)
        self.check_every = int(check_every)
        self.rmap_newton = int(rmap_newton)
        self.compile_enabled = bool(compile_net and self.dev.type == "cuda")

        self.u_net = GKAN(18, 2, neurons=neurons, mpnn=mpnn, degree=degree, kan=True).to(self.dev, self.udt)
        self.s_net = GKAN(6, 1, neurons=neurons, mpnn=mpnn, degree=degree, kan=True).to(self.dev, self.sdt)

        self._setup_compiled_fns()

        self.first_u = True
        self.first_s = True
        self.evals = [0, 0]
        self.iters = [0, 0]
        self.tm = dict(u_solve=0.0, s_solve=0.0, graph_build=0.0)
        self.zstore: Dict[Any, np.ndarray] = {}
        self.zstore_prev: Dict[Any, np.ndarray] = {}
        self.res_u_last = float("nan")
        self.res_s_last = float("nan")
        self.s_converged = True
        self.f_peak_norm = 0.0
        self._res_graph = None

        self._build_mesh_buffers(mesh)

    def _setup_compiled_fns(self) -> None:
        if self.compile_enabled:
            torch.autograd.graph.set_override_stale_capture_stream(True)
            self._u_net_fn = torch.compile(self.u_net, fullgraph=False)
            self._s_net_fn = torch.compile(self.s_net, fullgraph=False)
            self._pot_u_fn = torch.compile(self.condensed_potential)
            self._pot_s_fn = torch.compile(self._pot_s)
            self._proj_s_fn = torch.compile(self._proj_s_body)
            self._res_fn = torch.compile(self._res_body)
            self._eval_const_fn = torch.compile(self._const_eval_body)
        else:
            self._u_net_fn = self.u_net
            self._s_net_fn = self.s_net
            self._pot_u_fn = self.condensed_potential
            self._pot_s_fn = self._pot_s
            self._proj_s_fn = self._proj_s_body
            self._res_fn = self._res_body
            self._eval_const_fn = self._const_eval_body

    def _build_mesh_buffers(self, mesh: P1Mesh) -> None:
        t0 = time.perf_counter()
        self.mesh = mesh
        nn, ne = mesh.n_nodes, mesh.n_elems
        dev = self.dev

        self.sd_t = torch.tensor(mesh.sd, dtype=torch.long, device=dev)
        self.area_t = torch.tensor(mesh.area, dtype=F64, device=dev)
        self.gx_t = torch.tensor(mesh.gx, dtype=F64, device=dev)
        self.gy_t = torch.tensor(mesh.gy, dtype=F64, device=dev)
        self.free_t = torch.tensor(mesh.free_u, dtype=torch.long, device=dev)
        self.fixed_t = torch.tensor(mesh.fixed_u, dtype=torch.long, device=dev)

        dofs = np.stack(
            [2 * mesh.sd[:, 0], 2 * mesh.sd[:, 0] + 1,
             2 * mesh.sd[:, 1], 2 * mesh.sd[:, 1] + 1,
             2 * mesh.sd[:, 2], 2 * mesh.sd[:, 2] + 1],
            axis=1,
        )
        self.dofs_t = torch.tensor(dofs, dtype=torch.long, device=dev)

        B = np.zeros((ne, 3, 6), dtype=np.float64)
        for a in range(3):
            B[:, 0, 2 * a] = mesh.gx[:, a]
            B[:, 1, 2 * a + 1] = mesh.gy[:, a]
            B[:, 2, 2 * a] = mesh.gy[:, a]
            B[:, 2, 2 * a + 1] = mesh.gx[:, a]
        self.Bt_t = torch.tensor(B.transpose(0, 2, 1), dtype=F64, device=dev).contiguous()

        mask_flat = np.ones(2 * nn, dtype=np.float64)
        mask_flat[mesh.fixed_u] = 0.0
        self.mask_u = torch.tensor(mask_flat.reshape(nn, 2), dtype=F64, device=dev)
        self.ia = int(np.argmin(np.hypot(mesh.x - 40.0, mesh.y - 28.0)))
        self.ib = int(np.argmin(np.hypot(mesh.x - 40.0, mesh.y - 56.0)))
        self.dx_a_t = torch.tensor(mesh.x - mesh.x[self.ia], dtype=F64, device=dev)
        self.dy_a_t = torch.tensor(mesh.y - mesh.y[self.ia], dtype=F64, device=dev)
        self.dy_ab = float(mesh.y[self.ib] - mesh.y[self.ia])

        lumped = torch.zeros(nn, dtype=F64, device=dev)
        lumped.index_add_(0, self.sd_t.reshape(-1), (self.area_t / 3.0)[:, None].expand(-1, 3).reshape(-1))
        self.lumped = lumped.clamp_min(1e-30)
        self.h_nod = torch.sqrt(self.lumped)
        self.sigma_ref = self.mat.E * 1e-3
        self.inv_sh = (1.0 / (self.sigma_ref * self.h_nod)).repeat_interleave(2)
        self.n_free = int(self.free_t.numel())

        xy = np.column_stack([mesh.x, mesh.y])
        xmin, xmax = xy.min(axis=0), xy.max(axis=0)
        xn = 2.0 * (xy - xmin) / np.maximum(xmax - xmin, 1e-12) - 1.0
        self.xn_t = torch.tensor(xn, dtype=F64, device=dev)

        is_fix = np.zeros(nn, dtype=np.float64)
        is_fix[mesh.fixed_u // 2] = 1.0
        self.is_fix_t = torch.tensor(is_fix, dtype=F64, device=dev)

        from epf.cts_mesh import CTS_PIN_CENTERS
        dx_t = mesh.x - 21.8
        dy_t = mesh.y - 28.0
        r_t = np.hypot(dx_t, dy_t)
        th_t = np.arctan2(dy_t, dx_t)
        geom_cols = [
            np.log10(r_t + 0.05) + 0.3,
            np.cos(th_t),
            np.sin(th_t),
        ]
        for cx_p, cy_p in CTS_PIN_CENTERS:
            dp = np.hypot(mesh.x - cx_p, mesh.y - cy_p)
            geom_cols.append(np.log10(np.maximum(dp - 3.0, 0.0) + 0.1) + 0.5)
        self.geom_feat_t = torch.tensor(np.column_stack(geom_cols), dtype=F64, device=dev)
        self.total_area = float(np.sum(mesh.area))

        Me_unit = np.array([[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]], dtype=np.float64) / 12.0
        self.Me_t = self.area_t[:, None, None] * torch.tensor(Me_unit, dtype=F64, device=dev)[None, :, :]
        self.Ke_t = self.area_t[:, None, None] * (
            self.gx_t[:, :, None] * self.gx_t[:, None, :] + self.gy_t[:, :, None] * self.gy_t[:, None, :]
        )
        self.Me_diag_t = self.area_t / 6.0
        self.Ke_diag_t = self.area_t[:, None] * (self.gx_t * self.gx_t + self.gy_t * self.gy_t)

        self.graph_u = _build_gkan_graph(mesh, self.udt, dev)
        self.graph_s = _build_gkan_graph(mesh, self.sdt, dev)

        self.Iu: Dict[str, torch.Tensor] = dict(
            ufeat=torch.zeros(nn, 18, dtype=self.udt, device=dev),
            zprev=torch.zeros(nn, 2, dtype=F64, device=dev),
            base=torch.zeros(nn, 2, dtype=F64, device=dev),
            ge=torch.ones(ne, dtype=F64, device=dev),
            ep0=torch.zeros(ne, 4, dtype=F64, device=dev),
            p0=torch.zeros(ne, dtype=F64, device=dev),
            a0=torch.zeros(ne, 4, dtype=F64, device=dev),
            f_ext=torch.zeros(2 * nn, dtype=F64, device=dev),
            scale=torch.tensor(1.0, dtype=F64, device=dev),
        )
        self.Is: Dict[str, torch.Tensor] = dict(
            sfeat=torch.zeros(nn, 6, dtype=self.sdt, device=dev),
            drive=torch.zeros(ne, dtype=F64, device=dev),
            fdeg=torch.ones(ne, dtype=F64, device=dev),
            cset=torch.zeros(nn, dtype=F64, device=dev),
            d_lo=torch.zeros(nn, dtype=F64, device=dev),
            e0=torch.tensor(0.0, dtype=F64, device=dev),
            scale=torch.tensor(1.0 / (self.pf.Gc * 40.0), dtype=F64, device=dev),
        )
        self._z_cur = torch.zeros(nn, 2, dtype=F64, device=dev)
        self._d_cur = torch.zeros(nn, dtype=F64, device=dev)
        self._res_out = torch.zeros(2, dtype=F64, device=dev)
        self._res_graph = None
        self._proj_s_in = torch.zeros(nn, dtype=F64, device=dev)
        self._proj_s_out = torch.zeros((), dtype=F64, device=dev)
        self._proj_s_graph = None

        self.uopt = FusedLBFGS(self.u_net, self._loss_u, self.Iu, self.history_u)
        self.sopt = FusedLBFGS(self.s_net, self._loss_s, self.Is, self.history_s)
        self.tm["graph_build"] += time.perf_counter() - t0

    def reset_mesh(self, new_mesh: P1Mesh, gr: Optional[NVBGrid] = None) -> None:

        def _xfer_bank(bank: Dict[Any, np.ndarray]) -> Dict[Any, np.ndarray]:
            out = {}
            for k, z_old in bank.items():
                z_tr = gr.transfer_nodal(z_old)
                z_tr_flat = z_tr.reshape(-1)
                z_tr_flat[new_mesh.fixed_u] = 0.0
                out[k] = z_tr_flat.reshape(-1, 2)
            return out

        if gr is not None and self.zstore:
            self.zstore = _xfer_bank(self.zstore)
            self.zstore_prev = _xfer_bank(self.zstore_prev)
        else:
            self.zstore.clear()
            self.zstore_prev.clear()
        if self.compile_enabled:
            torch._dynamo.reset()
            self._setup_compiled_fns()
        self._build_mesh_buffers(new_mesh)

    def strain_from_u(self, u2: torch.Tensor) -> torch.Tensor:

        ux = u2[:, 0][self.sd_t]
        uy = u2[:, 1][self.sd_t]
        e11 = (self.gx_t * ux).sum(dim=1)
        e22 = (self.gy_t * uy).sum(dim=1)
        e12 = 0.5 * ((self.gy_t * ux).sum(dim=1) + (self.gx_t * uy).sum(dim=1))
        return torch.stack([e11, e22, e12], dim=1)

    def condensed_potential(
        self,
        u2: torch.Tensor,
        ge: torch.Tensor,
        ep0: torch.Tensor,
        p0: torch.Tensor,
        a0: torch.Tensor,
        f_ext: torch.Tensor,
    ) -> torch.Tensor:

        eps = self.strain_from_u(u2)
        mat = self.mat
        G, K = mat.G, mat.K
        sy0, Q, b, C, gam = mat.sy0, mat.Q, mat.b, mat.C, mat.gamma

        with torch.no_grad():
            res = constitutive_voce_af_amor_torch(
                eps, ep0, p0, a0, ge, mat, need_tangent=False, newton=self.rmap_newton
            )
            ep_n = res["ep"]
            p_n = res["p"]
            dp = res["dp"]
            X0 = res["X0"]
            dep_m = res["dep_m"]
            dpsi_iso = sy0 * dp + Q * (dp + (torch.exp(-b * p_n) - torch.exp(-b * p0)) / b)
            gdp = gam * dp
            log1p_gdp = torch.log1p(gdp)
            if gam > 0.0:
                kin_self = (C / (gam * gam)) * (gdp - log1p_gdp)
                fac_x0 = torch.where(gdp > 1e-12, log1p_gdp / gdp.clamp_min(1e-30), 1.0 - 0.5 * gdp)
            else:
                kin_self = 0.5 * C * dp * dp
                fac_x0 = torch.ones_like(dp)
            dep_d0 = (dep_m[:, 0] - dep_m[:, 1]) * INV2
            dep_d1 = (dep_m[:, 0] + dep_m[:, 1] - 2.0 * dep_m[:, 2]) * INV6
            dep_d2 = dep_m[:, 3]
            x0_dep = X0[:, 0] * dep_d0 + X0[:, 1] * dep_d1 + X0[:, 2] * dep_d2
            extra = dpsi_iso + kin_self + fac_x0 * x0_dep

        ee0 = eps[:, 0] - ep_n[:, 0]
        ee1 = eps[:, 1] - ep_n[:, 1]
        ee2 = -ep_n[:, 3]
        ee3 = SQ2 * (eps[:, 2] - ep_n[:, 2])
        tr = ee0 + ee1 + ee2
        tr_p = tr.clamp_min(0.0)
        tr_m = tr.clamp_max(0.0)
        dev0 = (ee0 - ee1) * INV2
        dev1 = (ee0 + ee1 - 2.0 * ee2) * INV6
        dev2 = ee3
        dev_n2 = dev0 * dev0 + dev1 * dev1 + dev2 * dev2

        psi_amor = ge * (0.5 * K * tr_p * tr_p + G * dev_n2) + 0.5 * K * tr_m * tr_m
        return (self.area_t * (psi_amor + ge * extra)).sum() - (f_ext * u2.reshape(-1)).sum()

    def _u_out(self, I: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self._u_net_fn(I["ufeat"], self.graph_u).double()

    def _u_field(self, z: torch.Tensor) -> torch.Tensor:

        u = self.U0 * z
        ux0 = u[self.ia, 0]
        uy0 = u[self.ia, 1]
        th = (u[self.ib, 0] - ux0) / self.dy_ab
        ux = u[:, 0] - ux0 - th * self.dy_a_t
        uy = u[:, 1] - uy0 + th * self.dx_a_t
        return torch.stack([ux, uy], dim=1) * self.mask_u

    def _loss_u(self, I: Dict[str, torch.Tensor]) -> torch.Tensor:
        z = I["zprev"] + self._u_out(I) - I["base"]
        self._z_cur.copy_(z.detach())
        u2 = self._u_field(z)
        return self._pot_u_fn(u2, I["ge"], I["ep0"], I["p0"], I["a0"], I["f_ext"]) * I["scale"]

    @torch.no_grad()
    def _res_body(self) -> None:
        I = self.Iu
        u2 = self._u_field(self._z_cur)
        eps = self.strain_from_u(u2)
        res = constitutive_voce_af_amor_torch(
            eps, I["ep0"], I["p0"], I["a0"], I["ge"], self.mat, need_tangent=False, newton=self.rmap_newton
        )
        fe = self.area_t[:, None] * torch.bmm(self.Bt_t, res["stress"].unsqueeze(-1)).squeeze(-1)
        f_int = torch.zeros(2 * self.mesh.n_nodes, dtype=F64, device=self.dev)
        f_int.index_add_(0, self.dofs_t.reshape(-1), fe.reshape(-1))
        f_ext = I["f_ext"]
        r = f_ext[self.free_t] - f_int[self.free_t]
        self._res_out[0] = torch.linalg.norm(r)
        self._res_out[1] = torch.linalg.norm(f_ext[self.free_t])

    @torch.no_grad()
    def _eval_res_fast(self, z: Optional[torch.Tensor] = None) -> float:

        if z is not None:
            self._z_cur.copy_(z)
        if self.dev.type == "cuda":
            if self._res_graph is None:
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        self._res_fn()
                torch.cuda.current_stream().wait_stream(s)
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr):
                    self._res_fn()
                self._res_graph = gr
            self._res_graph.replay()
        else:
            self._res_fn()
        rn, fn = self._res_out.tolist()
        if fn > self.f_peak_norm:
            self.f_peak_norm = fn
        f_scale = max(fn, self.f_peak_norm, 1e-12)
        return rn / f_scale

    @torch.no_grad()
    def _const_eval_body(
        self, u2: torch.Tensor, ge: torch.Tensor, ep0: torch.Tensor, p0: torch.Tensor, a0: torch.Tensor, f_ext: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        eps = self.strain_from_u(u2)
        res = constitutive_voce_af_amor_torch(eps, ep0, p0, a0, ge, self.mat, need_tangent=False, newton=5)
        fe = self.area_t[:, None] * torch.bmm(self.Bt_t, res["stress"].unsqueeze(-1)).squeeze(-1)
        f_int = torch.zeros(2 * self.mesh.n_nodes, dtype=F64, device=self.dev)
        f_int.index_add_(0, self.dofs_t.reshape(-1), fe.reshape(-1))
        r = f_ext[self.free_t] - f_int[self.free_t]
        return torch.linalg.norm(r), torch.linalg.norm(f_ext[self.free_t]), res

    @torch.no_grad()
    def _eval_u_residual(
        self, u2: torch.Tensor, ge: torch.Tensor, ep0: torch.Tensor, p0: torch.Tensor, a0: torch.Tensor, f_ext: torch.Tensor
    ) -> Tuple[float, Dict[str, torch.Tensor]]:

        rn_t, fn_t, res = self._eval_const_fn(u2, ge, ep0, p0, a0, f_ext)
        rn, fn = torch.stack([rn_t, fn_t]).tolist()
        if fn > self.f_peak_norm:
            self.f_peak_norm = fn
        f_scale = max(fn, self.f_peak_norm, 1e-12)
        return rn / f_scale, res

    def _nodal_avg(self, cell_val: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(self.mesh.n_nodes, dtype=F64, device=self.dev)
        w = (self.area_t * cell_val / 3.0)[:, None].expand(-1, 3)
        out.index_add_(0, self.sd_t.reshape(-1), w.reshape(-1))
        return out / self.lumped

    def solve_mechanics(
        self,
        st: CTSState,
        d_cur: np.ndarray | torch.Tensor,
        f_ext: np.ndarray | torch.Tensor,
        tol: Optional[float] = None,
        max_iter: Optional[int] = None,
        warm_key: Any = None,
        u_init: Optional[np.ndarray | torch.Tensor] = None,
        is_inner: bool = False,
        gpu_ctx: Optional[Dict[str, torch.Tensor]] = None,
        return_gpu: bool = False,
    ) -> Tuple[Any, Dict[str, Any], float, bool]:
        t0 = time.perf_counter()
        dev = self.dev
        I = self.Iu
        tol = self.tol_u if tol is None else tol
        max_iter = self.nu if max_iter is None else max_iter

        d_t = d_cur if isinstance(d_cur, torch.Tensor) else torch.tensor(d_cur, dtype=F64, device=dev)
        q = 1.0 - d_t[self.sd_t]
        ge = self.pf.kappa + p1_moment2_torch(q[:, 0], q[:, 1], q[:, 2])
        if gpu_ctx is not None:
            ep0 = gpu_ctx["ep0"]
            p0 = gpu_ctx["p0"]
            a0 = gpu_ctx["a0"]
            f_ext_t = gpu_ctx["f_ext"]
            p_norm = gpu_ctx["p_norm"]
            fx_norm = gpu_ctx["fx_norm"]
            fy_norm = gpu_ctx["fy_norm"]
        else:
            ep0 = torch.tensor(st.ep, dtype=F64, device=dev)
            p0 = torch.tensor(st.p, dtype=F64, device=dev)
            a0 = torch.tensor(st.a, dtype=F64, device=dev)
            f_ext_t = f_ext if isinstance(f_ext, torch.Tensor) else torch.tensor(f_ext, dtype=F64, device=dev)
            fx_n = f_ext_t[0::2]
            fy_n = f_ext_t[1::2]
            f_max = max(float(torch.hypot(fx_n, fy_n).max().item()), 1e-12)
            fx_norm, fy_norm = fx_n / f_max, fy_n / f_max
            p_nod = self._nodal_avg(p0)
            p_norm = p_nod / (p_nod + self.mat.sy0 / self.mat.E)

        I["ge"].copy_(ge)
        if not is_inner:
            I["ep0"].copy_(ep0)
            I["p0"].copy_(p0)
            I["a0"].copy_(a0)
            I["f_ext"].copy_(f_ext_t)
            I["scale"].fill_(1.0 / (161.0 * self.U0 * math.sqrt(self.total_area)))

        def _pot_val(z_try: torch.Tensor) -> float:
            with torch.no_grad():
                v = float(self._pot_u_fn(self._u_field(z_try), ge, ep0, p0, a0, f_ext_t).item())
            return v if math.isfinite(v) else float("inf")

        u_seed = st.u if u_init is None else u_init
        if isinstance(u_seed, torch.Tensor):
            z_st = (u_seed.reshape(-1, 2) / self.U0) * self.mask_u
        else:
            z_st = torch.tensor(u_seed.reshape(-1, 2) / self.U0, dtype=F64, device=dev) * self.mask_u
        best_z = z_st
        best_pi = _pot_val(z_st)

        if not is_inner:
            if float(z_st.abs().max().item()) > 1e-12:
                for ratio in (0.05, 0.2, 0.3333333333333333, 0.5, 0.6666666666666666, 0.75, 1.3333333333333333, 1.5, 2.0, 4.0, 5.0):
                    z_sc = z_st * ratio
                    pi_sc = _pot_val(z_sc)
                    if pi_sc < best_pi:
                        best_z, best_pi = z_sc, pi_sc

            if warm_key is not None and warm_key in self.zstore:
                z_cand = torch.tensor(self.zstore[warm_key], dtype=F64, device=dev) * self.mask_u
                pi_cand = _pot_val(z_cand)
                if pi_cand < best_pi:
                    best_z, best_pi = z_cand, pi_cand
                if warm_key in self.zstore_prev:
                    z_prev_c = torch.tensor(self.zstore_prev[warm_key], dtype=F64, device=dev) * self.mask_u
                    z_ext = (2.0 * z_cand - z_prev_c) * self.mask_u
                    pi_ext = _pot_val(z_ext)
                    if pi_ext < best_pi:
                        best_z, best_pi = z_ext, pi_ext

        best_r = self._eval_res_fast(best_z)
        self.res_u_last = best_r

        def _to_np(res_t: Dict[str, torch.Tensor]) -> Dict[str, np.ndarray]:
            return {
                k: res_t[k].detach().cpu().numpy()
                for k in ("stress", "psi_plus", "psi_I", "psi_II", "psi_minus", "ep", "p", "a", "dp", "Dref")
            }

        if best_r <= min(tol, self.tol_u_skip):
            u_skip = self._u_field(best_z)
            r_full, best_res = self._eval_u_residual(u_skip, ge, ep0, p0, a0, f_ext_t)
            self.res_u_last = r_full
            self.tm["u_solve"] += time.perf_counter() - t0
            if return_gpu:
                return u_skip.reshape(-1), best_res, r_full, True
            return u_skip.reshape(-1).detach().cpu().numpy(), _to_np(best_res), r_full, True

        core_feat = torch.stack(
            [
                self.xn_t[:, 0], self.xn_t[:, 1], fx_norm, fy_norm,
                self.is_fix_t, d_t, p_norm, best_z[:, 0], best_z[:, 1],
            ],
            dim=1,
        )
        feat = torch.cat([core_feat, self.geom_feat_t], dim=1).to(self.udt)
        I["ufeat"].copy_(feat)
        I["zprev"].copy_(best_z)
        self._z_cur.copy_(best_z)

        with torch.no_grad():
            I["base"].copy_(self._u_out(I))

        done = [False]
        is_cold = self.first_u
        use_plat = (not is_cold) and (self.tau_plat > 0.0) and (self.q_u > 0)
        prev_r = [best_r]
        plat_run = [0]

        def check() -> bool:
            r = self._eval_res_fast(None)
            self.res_u_last = r
            if r <= tol:
                done[0] = True
                return True
            if use_plat and r <= self.tau_g:
                rel_drop = (prev_r[0] - r) / max(prev_r[0], 1e-12)
                if rel_drop < self.tau_plat:
                    plat_run[0] += 1
                else:
                    plat_run[0] = 0
                if plat_run[0] >= self.q_u:
                    done[0] = True
                    return True
            else:
                plat_run[0] = 0
            if r < prev_r[0]:
                prev_r[0] = r
            return False

        budget = max(max_iter, self.nu_init) if is_cold else max_iter
        self.first_u = False
        keep_hist = (best_r < 2.0)
        if not keep_hist:
            self.uopt.reset_memory()
        theta_u_bak = self.uopt.theta.detach().clone()
        it, ne_ev, f_final = self.uopt.run(
            budget, self.rel_tol_u, max_backtrack=12, keep_history=keep_hist,
            check=check, check_every=self.check_every, check_first=False,
        )
        self.evals[0] += max(ne_ev, 1)
        self.iters[0] += it

        if not bool(torch.isfinite(self.uopt.theta).all().item()):
            with torch.no_grad():
                self.uopt.theta.copy_(theta_u_bak)
                self._z_cur.copy_(best_z)
            self.uopt.reset_memory()
            pi_commit = best_pi
        else:
            pi_commit = f_final / float(I["scale"].item()) if math.isfinite(f_final) else float("inf")
        r_commit, res_commit = self._eval_u_residual(self._u_field(self._z_cur), ge, ep0, p0, a0, f_ext_t)
        self.res_u_last = r_commit
        last_res = res_commit
        done[0] = (r_commit <= tol) or ((it < budget) and math.isfinite(r_commit) and (r_commit <= self.tau_g))

        if (
            (not math.isfinite(self.res_u_last))
            or (not bool(torch.isfinite(self._z_cur).all().item()))
            or (pi_commit > best_pi + 1e-6 * max(abs(best_pi), 1.0))
        ):
            with torch.no_grad():
                self.uopt.theta.copy_(theta_u_bak)
                self._z_cur.copy_(best_z)
            self.uopt.reset_memory()
            r_fb, res_fb = self._eval_u_residual(self._u_field(best_z), ge, ep0, p0, a0, f_ext_t)
            self.res_u_last = r_fb
            last_res = res_fb
            done[0] = (r_fb <= self.tau_g)

        u_final = self._u_field(self._z_cur)
        self.tm["u_solve"] += time.perf_counter() - t0
        if return_gpu:
            return u_final.reshape(-1), last_res, self.res_u_last, done[0]
        return u_final.reshape(-1).detach().cpu().numpy(), _to_np(last_res), self.res_u_last, done[0]

    def _d_field(self, I: Dict[str, torch.Tensor]) -> torch.Tensor:
        z = self._s_net_fn(I["sfeat"], self.graph_s).double().squeeze(-1)
        return I["cset"] + (1.0 - I["cset"]) * torch.sigmoid(z - 4.0)

    def _pot_s(self, d: torch.Tensor, drive: torch.Tensor, fdeg: torch.Tensor) -> torch.Tensor:
        de = d[self.sd_t]
        dx = (self.gx_t * de).sum(dim=1)
        dy = (self.gy_t * de).sum(dim=1)
        q1 = self.area_t * (dx * dx + dy * dy)
        s_de = de.sum(dim=1)
        q2 = (self.area_t / 12.0) * (s_de * s_de + (de * de).sum(dim=1))
        lin = (2.0 * drive * self.area_t / 3.0 * s_de).sum()
        ac = (self.pf.Gc / self.pf.ell) * fdeg
        bc = (self.pf.Gc * self.pf.ell) * fdeg
        return 0.5 * (bc * q1 + (2.0 * drive + ac) * q2).sum() - lin

    def _loss_s(self, I: Dict[str, torch.Tensor]) -> torch.Tensor:
        d = self._d_field(I)
        self._d_cur.copy_(d.detach())
        pen = 0.5 * (self.pf.Gc / self.pf.ell) * (self.lumped * torch.relu(I["d_lo"] - d) ** 2).sum()
        return (self._pot_s_fn(d, I["drive"], I["fdeg"]) + 50.0 * pen) * I["scale"]

    @torch.no_grad()
    def _proj_s_body(
        self, d_cand: torch.Tensor, drive: torch.Tensor, fdeg: torch.Tensor, d_lo: torch.Tensor
    ) -> torch.Tensor:
        x = torch.clamp(torch.maximum(d_cand.detach(), d_lo), 0.0, 1.0)
        de = x[self.sd_t]
        dx = (self.gx_t * de).sum(dim=1, keepdim=True)
        dy = (self.gy_t * de).sum(dim=1, keepdim=True)
        ks = self.area_t[:, None] * (self.gx_t * dx + self.gy_t * dy)
        ms = (self.area_t / 12.0)[:, None] * (de.sum(dim=1, keepdim=True) + de)
        ac = (self.pf.Gc / self.pf.ell) * fdeg
        bc = (self.pf.Gc * self.pf.ell) * fdeg
        loc = bc[:, None] * ks + (2.0 * drive + ac)[:, None] * ms - (2.0 * drive * self.area_t / 3.0)[:, None]
        grad = torch.zeros(self.mesh.n_nodes, dtype=F64, device=self.dev)
        grad.index_add_(0, self.sd_t.reshape(-1), loc.reshape(-1))

        diag_loc = bc[:, None] * self.Ke_diag_t + (2.0 * drive + ac)[:, None] * self.Me_diag_t[:, None]
        diag = torch.zeros(self.mesh.n_nodes, dtype=F64, device=self.dev)
        diag.index_add_(0, self.sd_t.reshape(-1), diag_loc.reshape(-1))
        diag = diag.clamp_min(1e-30)

        step = x - torch.clamp(torch.maximum(x - grad / diag, d_lo), 0.0, 1.0)
        mask = x >= 0.999
        return torch.where(mask, torch.zeros_like(step), step).abs().max()

    @torch.no_grad()
    def _proj_s_graph_body(self) -> None:
        I = self.Is
        self._proj_s_out.copy_(self._proj_s_fn(self._proj_s_in, I["drive"], I["fdeg"], I["d_lo"]))

    @torch.no_grad()
    def _eval_proj_s_fast(self, d_cand: torch.Tensor) -> float:

        self._proj_s_in.copy_(d_cand)
        if self.dev.type == "cuda":
            if self._proj_s_graph is None:
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        self._proj_s_graph_body()
                torch.cuda.current_stream().wait_stream(s)
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr):
                    self._proj_s_graph_body()
                self._proj_s_graph = gr
            self._proj_s_graph.replay()
        else:
            self._proj_s_graph_body()
        return float(self._proj_s_out.item())

    @torch.no_grad()
    def projected_s_res(
        self, d_cand: torch.Tensor, drive: torch.Tensor, fdeg: torch.Tensor, d_lo: torch.Tensor
    ) -> float:
        return float(self._proj_s_fn(d_cand, drive, fdeg, d_lo).item())

    def solve_phase(
        self,
        drive: np.ndarray | torch.Tensor,
        fdeg: np.ndarray | torch.Tensor,
        d_lo: np.ndarray | torch.Tensor,
        d_init: np.ndarray | torch.Tensor,
        tol: Optional[float] = None,
        max_iter: Optional[int] = None,
        return_gpu: bool = False,
    ) -> Tuple[Any, float]:
        t0 = time.perf_counter()
        dev = self.dev
        tol = self.tol_s if tol is None else tol
        max_iter = self.nd if max_iter is None else max_iter

        drive_t = drive if isinstance(drive, torch.Tensor) else torch.tensor(drive, dtype=F64, device=dev)
        fdeg_t = fdeg if isinstance(fdeg, torch.Tensor) else torch.tensor(fdeg, dtype=F64, device=dev)
        dlo_t = d_lo if isinstance(d_lo, torch.Tensor) else torch.tensor(d_lo, dtype=F64, device=dev)

        I = self.Is
        I["drive"].copy_(drive_t)
        I["fdeg"].copy_(fdeg_t)
        I["d_lo"].copy_(dlo_t)

        r_lo = self._eval_proj_s_fast(dlo_t)
        if r_lo <= tol:
            self.res_s_last = r_lo
            self.s_converged = True
            self.tm["s_solve"] += time.perf_counter() - t0
            if return_gpu:
                return dlo_t.clone(), r_lo
            return (dlo_t.detach().cpu().numpy() if isinstance(d_lo, torch.Tensor) else d_lo.copy()), r_lo

        cset_t = (dlo_t >= 0.999).double()
        f_nod = self._nodal_avg(fdeg_t)
        dr_nod = self._nodal_avg(drive_t)
        dr_norm = dr_nod / (dr_nod + self.pf.Gc / (2.0 * self.pf.ell))
        sfeat = torch.stack(
            [self.xn_t[:, 0], self.xn_t[:, 1], dlo_t, cset_t, f_nod, dr_norm], dim=1
        ).to(self.sdt)

        I["cset"].copy_(cset_t)
        I["sfeat"].copy_(sfeat)

        done = [False]

        def check() -> bool:
            r = self._eval_proj_s_fast(self._d_cur)
            self.res_s_last = r
            done[0] = r <= tol
            return done[0]

        budget = max(max_iter, self.nd_init) if self.first_s else max_iter
        self.first_s = False
        theta_s_bak = self.sopt.theta.detach().clone()
        chk_s = min(self.check_every, 6)
        it, ne_ev, _ = self.sopt.run(
            budget, self.rel_tol_s, max_backtrack=8, keep_history=True,
            check=check, check_every=chk_s, check_first=False,
        )
        s_bad = not bool(torch.isfinite(self.sopt.theta).all().item())
        if s_bad:
            with torch.no_grad():
                self.sopt.theta.copy_(theta_s_bak)
            self.sopt.reset_memory()
            it2, ne2, _ = self.sopt.run(
                budget, self.rel_tol_s, max_backtrack=12, keep_history=False,
                check=check, check_every=chk_s, check_first=False,
            )
            it += it2
            ne_ev += ne2
            if not bool(torch.isfinite(self.sopt.theta).all().item()):
                with torch.no_grad():
                    self.sopt.theta.copy_(theta_s_bak)
                    self._d_cur.copy_(dlo_t)
                self.sopt.reset_memory()
        self.evals[1] += max(ne_ev, 1)
        self.iters[1] += it
        if not done[0]:
            check()
        self.s_converged = done[0]

        with torch.no_grad():
            d_cand = self._d_cur
            if not bool(torch.isfinite(d_cand).all().item()):
                self.sopt.theta.copy_(theta_s_bak)
                d_out = dlo_t
                self.sopt.reset_memory()
            else:
                d_out = torch.clamp(torch.maximum(d_cand, dlo_t), 0.0, 1.0)
        self.tm["s_solve"] += time.perf_counter() - t0
        if return_gpu:
            return d_out, self.res_s_last
        return d_out.detach().cpu().numpy(), self.res_s_last


def coupled_step_dem(
    solver: CTSDEMSolver,
    st: CTSState,
    f_ext: np.ndarray,
    accumulate: bool = True,
    warm_key: Any = None,
    u_tol_override: Optional[float] = None,
    u_iter_override: Optional[int] = None,
) -> StepReport:

    dev = solver.dev
    pf = solver.pf
    d_lo_t = torch.tensor(st.d_old, dtype=F64, device=dev)
    d_cur_t = torch.maximum(torch.tensor(st.d, dtype=F64, device=dev), d_lo_t)
    q_lo_t = 1.0 - d_lo_t[solver.sd_t]
    s_lo_t = q_lo_t[:, 0] + q_lo_t[:, 1] + q_lo_t[:, 2]
    wd_t = (s_lo_t * s_lo_t + q_lo_t[:, 0] ** 2 + q_lo_t[:, 1] ** 2 + q_lo_t[:, 2] ** 2) / 12.0

    ep0_t = torch.tensor(st.ep, dtype=F64, device=dev)
    p0_t = torch.tensor(st.p, dtype=F64, device=dev)
    a0_t = torch.tensor(st.a, dtype=F64, device=dev)
    f_ext_t = torch.tensor(f_ext, dtype=F64, device=dev)
    ae_t = torch.tensor(st.ae, dtype=F64, device=dev)
    ap_t = torch.tensor(st.ap, dtype=F64, device=dev)
    psi_prev_t = torch.tensor(st.psi_prev, dtype=F64, device=dev)
    fx_n = f_ext_t[0::2]
    fy_n = f_ext_t[1::2]
    f_max = max(float(torch.hypot(fx_n, fy_n).max().item()), 1e-12)
    p_nod = solver._nodal_avg(p0_t)
    gpu_ctx = dict(
        ep0=ep0_t, p0=p0_t, a0=a0_t, f_ext=f_ext_t,
        fx_norm=fx_n / f_max, fy_norm=fy_n / f_max,
        p_norm=p_nod / (p_nod + solver.mat.sy0 / solver.mat.E),
    )

    small_run = 0
    how = "cap"
    last_force = float("inf")
    last_kkt = float("inf")
    last_res_t = None
    u_sol_t = torch.tensor(st.u, dtype=F64, device=dev)
    k_used = 0
    d_prev_t = d_cur_t.clone()
    prev_r_t = torch.zeros_like(d_cur_t)
    tol_u_eff = solver.tol_u if u_tol_override is None else u_tol_override
    inv_gc_ratio = 1.0 / pf.gc_ratio

    for k in range(1, solver.kmax + 1):
        k_used = k
        if u_iter_override is not None:
            u_budget = u_iter_override if k == 1 else max(u_iter_override // 2, 20)
        else:
            u_budget = solver.nu if k == 1 else solver.nu_inner
        u_sol_t, res_t, f_rel, ok_u = solver.solve_mechanics(
            st, d_cur_t, f_ext_t,
            tol=tol_u_eff,
            max_iter=u_budget,
            warm_key=warm_key if k == 1 else None,
            u_init=u_sol_t if k > 1 else None,
            is_inner=(k > 1),
            gpu_ctx=gpu_ctx,
            return_gpu=True,
        )
        last_force = f_rel
        last_res_t = res_t
        if not math.isfinite(f_rel):
            return StepReport(False, k, True, f_rel, last_kkt)

        if pf.gc_ratio == 1.0:
            psi_p_t = res_t["psi_plus"]
            dref_eff_t = res_t["Dref"]
        else:
            psi_p_t = res_t["psi_I"] + inv_gc_ratio * res_t["psi_II"]
            dref_eff_t = inv_gc_ratio * res_t["Dref"]

        if accumulate:
            dae_t = wd_t * torch.clamp(torch.clamp(psi_p_t, min=0.0) - torch.clamp(psi_prev_t, min=0.0), min=0.0)
            dap_t = wd_t * (1.0 - pf.chi) * torch.clamp(dref_eff_t, min=0.0)
            alpha_t = torch.clamp(ae_t + dae_t + ap_t + dap_t, min=0.0)
        else:
            alpha_t = torch.clamp(ae_t + ap_t, min=0.0)
        fdeg_t = (pf.alphaT / (pf.alphaT + alpha_t)) ** 2

        d_raw_t, s_res = solver.solve_phase(
            psi_p_t, fdeg_t, d_lo_t, d_cur_t, tol=solver.tol_s, max_iter=solver.nd, return_gpu=True
        )
        last_kkt = s_res
        d_raw_t = torch.clamp(torch.maximum(d_raw_t, d_lo_t), 0.0, 1.0)
        diff_t = d_raw_t - d_cur_t
        err_d = float(diff_t.abs().max().item())

        small = err_d < solver.tau_p
        small_run = (small_run + 1) if small else 0
        certified = ok_u and solver.s_converged
        guarded = (f_rel <= solver.tau_g) and (s_res <= solver.tau_g_s)

        if err_d <= 1e-12 and solver.s_converged and math.isfinite(f_rel):
            d_cur_t = d_raw_t
            how = "cert"
            break
        if small and certified:
            d_cur_t = d_raw_t
            how = "cert"
            break
        if small_run >= solver.q_persist and guarded:
            d_cur_t = d_raw_t
            how = "persist"
            break

        free_mask = ((d_raw_t > d_lo_t + 1e-12) & (d_raw_t < 1.0 - 1e-12)) | (
            (d_cur_t > d_lo_t + 1e-12) & (d_cur_t < 1.0 - 1e-12)
        )
        if k > 1 and bool(free_mask.any().item()):
            dd = d_cur_t[free_mask] - d_prev_t[free_mask]
            dr = diff_t[free_mask] - prev_r_t[free_mask]
            den_f, num_f = torch.stack([(dd * dd).sum(), (dd * dr).sum()]).tolist()
            if den_f > 1e-24:
                theta_f = min(max(-1.0 - num_f / den_f, 0.0), 9.0)
            else:
                theta_f = 0.0
        else:
            theta_f = 0.0
        omega = 1.0 / (1.0 + theta_f)
        d_prev_t = d_cur_t
        prev_r_t = diff_t
        d_cur_t = torch.clamp(torch.maximum(d_cur_t + omega * diff_t, d_lo_t), 0.0, 1.0)

    ok_commit = (how != "cap") or (last_force <= 5.0 * solver.tau_g and last_res_t is not None)
    if ok_commit and last_res_t is not None:
        u_sol = u_sol_t.detach().cpu().numpy()
        d_cur = d_cur_t.detach().cpu().numpy()
        st.u[:] = u_sol
        st.d[:] = d_cur
        st.d_old[:] = d_cur
        st.ep[:] = last_res_t["ep"].detach().cpu().numpy()
        st.p[:] = last_res_t["p"].detach().cpu().numpy()
        st.a[:] = last_res_t["a"].detach().cpu().numpy()
        if pf.gc_ratio == 1.0:
            psi_f_t = last_res_t["psi_plus"]
            dref_f_t = last_res_t["Dref"]
        else:
            psi_f_t = last_res_t["psi_I"] + inv_gc_ratio * last_res_t["psi_II"]
            dref_f_t = inv_gc_ratio * last_res_t["Dref"]
        psi_f_pos = torch.clamp(psi_f_t, min=0.0)
        if accumulate:
            st.ae[:] = (ae_t + wd_t * torch.clamp(psi_f_pos - torch.clamp(psi_prev_t, min=0.0), min=0.0)).detach().cpu().numpy()
            st.ap[:] = (ap_t + wd_t * (1.0 - pf.chi) * torch.clamp(dref_f_t, min=0.0)).detach().cpu().numpy()
        psi_f_np = psi_f_pos.detach().cpu().numpy()
        st.psi_prev[:] = psi_f_np
        st.H[:] = np.maximum(st.H, psi_f_np)
        if warm_key is not None and math.isfinite(last_force):
            z_final = (u_sol.reshape(-1, 2) / solver.U0).copy()
            if warm_key in solver.zstore:
                solver.zstore_prev[warm_key] = solver.zstore[warm_key]
            solver.zstore[warm_key] = z_final
        return StepReport(True, k_used, how == "cap", last_force, last_kkt)

    return StepReport(False, k_used, True, last_force, last_kkt)


def run_one_cycle_dem(
    solver: CTSDEMSolver,
    st: CTSState,
    f_peak: np.ndarray,
    stage_tag: str,
    R_ratio: float = 0.05,
) -> StepReport:
    seq = (0.75, 0.50, 0.25, R_ratio, 0.25, 0.50, 0.75, 1.0)
    tot_it = 0
    capped = False
    max_f = 0.0
    max_k = 0.0
    for idx, lam in enumerate(seq):
        f_cur = lam * f_peak
        if lam < 0.999:
            rep = coupled_step_dem(
                solver, st, f_cur, accumulate=True, warm_key=(stage_tag, idx),
                u_tol_override=solver.tol_u_unload, u_iter_override=solver.nu_unload,
            )
        else:
            rep = coupled_step_dem(solver, st, f_cur, accumulate=True, warm_key=(stage_tag, idx))
        tot_it += rep.stagger_iters
        capped = capped or rep.capped
        max_f = max(max_f, rep.force_rel)
        max_k = max(max_k, rep.kkt)
        if not rep.converged:
            return StepReport(False, tot_it, capped, max_f, max_k)
    return StepReport(True, tot_it, capped, max_f, max_k)


def _amr_refine_dem(
    gr: NVBGrid,
    mesh: P1Mesh,
    st: CTSState,
    beta_deg: float,
    Pmax: float,
    solver: CTSDEMSolver,
    hmin: float = 0.14,
    halo: float = 1.1,
    d_thresh: float = 0.08,
    p_thresh: float = 1.5e-2,
    max_passes: int = 6,
) -> Tuple[P1Mesh, np.ndarray, CTSState, bool]:
    refined = False
    cur_mesh = mesh
    cur_st = st
    f_ext = None
    for _ in range(max_passes):
        marked = nvb_mark_hcf(
            cur_mesh, cur_st.d, cur_st.p,
            hmin=hmin, halo=halo, d_thresh=d_thresh, p_thresh=p_thresh,
        )
        if not marked:
            break
        n_added = gr.refine(marked)
        if n_added <= 0:
            break
        new_mesh, f_ext, _ = compile_6hole_cts(gr, beta_deg, P_max_per_B=Pmax)
        cur_st = transfer_state_nvb(gr, cur_mesh, new_mesh, cur_st)
        cur_mesh = new_mesh
        refined = True
    if refined:
        solver.reset_mesh(cur_mesh, gr=gr)
    if f_ext is None:
        _, f_ext, _ = compile_6hole_cts(gr, beta_deg, P_max_per_B=Pmax)
    if refined:
        solver.f_peak_norm = float(np.linalg.norm(f_ext[cur_mesh.free_u]))
    return cur_mesh, f_ext, cur_st, refined


def run_cts_dem(
    beta_deg: float = 45.0,
    mode: str = "fixed",
    u_dtype: str = "float64",
    s_dtype: str = "float32",
    mesh_path: Optional[str | Path] = None,
    out_dir: str | Path = "runs/cts_xie2023/tmp_dem",
    da_pre_target: float = 0.30,
    da_mix_target: float = 4.30,
    Pmax: float = 1000.0,
    R_ratio: float = 0.05,
    alphaT: float = 2900.0,
    gc_ratio: float = 1.0,
    jump_cap: int = 2500,
    fixed_9k8: bool = True,
    neurons: int = 32,
    mpnn: int = 2,
    nu: int = 300,
    nu_init: int = 4000,
    nu_inner: int = 20,
    nu_unload: int = 100,
    nd: int = 19,
    nd_init: int = 1500,
    tol_u: float = 0.15,
    tol_s: float = 1.0e-4,
    tau_p: float = 1.0e-3,
    tau_g: float = 0.45,
    tau_g_s: float = 0.12,
    q_persist: int = 1,
    tau_plat: float = 0.02,
    q_u: int = 2,
    kmax: int = 40,
    compile_net: Optional[bool] = None,
    cpu_ref_summary: Optional[str | Path] = None,
    gpu_ref_summary: Optional[str | Path] = None,
    verbose: bool = True,
) -> Dict[str, Any]:

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    if mesh_path is not None:
        gr = load_gmsh22_to_nvb(mesh_path)
        a0 = 21.2 if "a212" in str(mesh_path) else 21.8
    elif mode == "fixed" and fixed_9k8:
        gr = make_fixed_fine_9k8_mesh(DEFAULT_MESH_DIR / "isotropic_cts_a218.msh", hmin=0.145)
        a0 = 21.8
    elif mode == "fixed":
        gr = load_gmsh22_to_nvb(DEFAULT_MESH_DIR / "fixed_fine_cts_a218.msh")
        a0 = 21.8
    else:
        mname = "isotropic_cts_a212.msh" if abs(beta_deg - 60.0) < 1.0 else "isotropic_cts_a218.msh"
        gr = load_gmsh22_to_nvb(DEFAULT_MESH_DIR / mname)
        a0 = 21.2 if abs(beta_deg - 60.0) < 1.0 else 21.8

    if mode == "amr":
        nvb_pre_refine_tip(gr, (a0, 28.0), hmin=0.14, halo=1.1, max_passes=6)

    pf = PhaseFieldParams(alphaT=alphaT, gc_ratio=gc_ratio)
    mesh, f_mode1, _ = compile_6hole_cts(gr, 0.0, P_max_per_B=Pmax)
    use_compile = (mode == "fixed") if compile_net is None else bool(compile_net)
    solver = CTSDEMSolver(
        mesh, GH4169_MAT, pf,
        neurons=neurons, mpnn=mpnn, u_dtype=u_dtype, s_dtype=s_dtype,
        nu=nu, nu_init=nu_init, nu_inner=nu_inner, nu_unload=nu_unload,
        nd=nd, nd_init=nd_init, tol_u=tol_u, tol_s=tol_s,
        tau_p=tau_p, tau_g=tau_g, tau_g_s=tau_g_s, q_persist=q_persist,
        tau_plat=tau_plat, q_u=q_u, kmax=kmax,
        compile_net=use_compile,
    )
    st = CTSState.zeros(mesh)
    origin_pre = (a0, 28.0)

    prog_path = out_path / "progress.csv"
    prog_file = prog_path.open("w", newline="", encoding="utf-8")
    prog_w = csv.writer(prog_file)
    prog_w.writerow([
        "block", "stage", "N_total", "N_mixed", "dN", "arc_mm",
        "tip_x", "tip_y", "angle_deg", "n_nodes", "n_elems",
        "stagger_iters", "capped", "p_max", "max_force_rel", "wall_s",
    ])
    prog_file.flush()

    block_id = 0
    N_total = 0
    N_pre = 0
    N_mixed = 0
    sim_N_hist: List[float] = []
    sim_arc_hist: List[float] = []
    saved_2mm = False
    saved_5mm = False
    total_capped = 0

    def log_row(stage: str, dN: int, sk: CrackSkeleton, rep: StepReport) -> None:
        nonlocal block_id, saved_2mm, saved_5mm, total_capped
        block_id += 1
        if rep.capped:
            total_capped += 1
        wall = time.perf_counter() - t_start
        ang = sk.angle_1_3 if math.isfinite(sk.angle_1_3) else -999.0
        prog_w.writerow([
            block_id, stage, N_total, N_mixed, dN,
            f"{sk.arc:.6f}", f"{sk.tip[0]:.5f}", f"{sk.tip[1]:.5f}", f"{ang:.3f}",
            mesh.n_nodes, mesh.n_elems, rep.stagger_iters, int(rep.capped),
            f"{float(st.p.max()):.6e}", f"{rep.force_rel:.3e}", f"{wall:.2f}",
        ])
        prog_file.flush()
        if stage == "stage3":
            sim_N_hist.append(float(N_mixed))
            sim_arc_hist.append(float(sk.arc))
            if (not saved_2mm) and sk.arc >= 2.0:
                save_fields_npz(mesh, st, out_path / "fields_a2mm.npz")
                saved_2mm = True
            if (not saved_5mm) and sk.arc >= 5.0:
                save_fields_npz(mesh, st, out_path / "fields_a5mm.npz")
                saved_5mm = True
        if verbose:
            vram_gb = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
            print(
                f"[{solver.name}|{mode}|b={beta_deg:.0f}] blk={block_id:3d} {stage:6s} "
                f"N={N_total:6d} (mix={N_mixed:6d}, dN={dN:4d}) arc={sk.arc:6.3f}mm "
                f"tip=({sk.tip[0]:.2f},{sk.tip[1]:.2f}) ang={ang:6.2f} "
                f"nn={mesh.n_nodes:5d} it={rep.stagger_iters:3d} cap={int(rep.capped)} "
                f"f={rep.force_rel:.1e} vram={vram_gb:.2f}GB t={wall:.1f}s",
                flush=True,
            )

    solver.f_peak_norm = float(np.linalg.norm(f_mode1[mesh.free_u]))
    for lam in (0.25, 0.50, 0.75, 1.0):
        rep = coupled_step_dem(
            solver, st, lam * f_mode1, accumulate=True, warm_key=("ramp", lam),
        )
        if not rep.converged:
            raise RuntimeError(f"DEM initial ramp failed at lam={lam}, f={rep.force_rel:.2e}")
    if mode == "amr":
        mesh, f_mode1, st, _ = _amr_refine_dem(gr, mesh, st, 0.0, Pmax, solver)

    sk_pre = extract_cts_skeleton(mesh, st.d, origin_pre)
    m_jump = 60
    for _ in range(2):
        rep = run_one_cycle_dem(solver, st, f_mode1, "s1", R_ratio=R_ratio)
        if not rep.converged:
            raise RuntimeError("DEM Stage 1 baseline cycle failed")
        N_total += 1
        N_pre += 1
        if mode == "amr":
            mesh, f_mode1, st, _ = _amr_refine_dem(gr, mesh, st, 0.0, Pmax, solver)
        sk_pre = extract_cts_skeleton(mesh, st.d, origin_pre)
        log_row("stage1", 1, sk_pre, rep)
        if sk_pre.arc >= da_pre_target:
            break

    while sk_pre.arc < da_pre_target:
        ae0, ap0 = st.ae.copy(), st.ap.copy()
        rep1 = run_one_cycle_dem(solver, st, f_mode1, "s1", R_ratio=R_ratio)
        if not rep1.converged:
            raise RuntimeError("DEM Stage 1 rate cycle failed")
        N_total += 1
        N_pre += 1
        sk_pre = extract_cts_skeleton(mesh, st.d, origin_pre)
        if sk_pre.arc >= da_pre_target:
            log_row("stage1", 1, sk_pre, rep1)
            break

        dae_c = np.maximum(st.ae - ae0, 0.0)
        dap_c = np.maximum(st.ap - ap0, 0.0)
        snap = st.copy()
        arc_before = sk_pre.arc
        m_try = min(m_jump, jump_cap)
        jumped = False
        while m_try >= 1:
            st.restore(snap)
            n_sub = 2 if (m_try >= 80 and arc_before > 1e-3) else 1
            sub_steps = (m_try // 2, m_try - m_try // 2) if n_sub == 2 else (m_try,)
            ok_sub = True
            repj = rep1
            mid_snap = None
            mid_rep = None
            for s_idx, djn in enumerate(sub_steps):
                st.ae[:] = st.ae + djn * dae_c
                st.ap[:] = st.ap + djn * dap_c
                repj = coupled_step_dem(solver, st, f_mode1, accumulate=False, warm_key=("s1", 7))
                if not repj.converged:
                    ok_sub = False
                    break
                if n_sub == 2 and s_idx == 0:
                    mid_snap = st.copy()
                    mid_rep = repj
            da_pre_lim = min(0.18, max(0.03, 0.7 * da_pre_target))
            if ok_sub:
                sk_try = extract_cts_skeleton(mesh, st.d, origin_pre)
                da_step = sk_try.arc - arc_before
                if da_step <= da_pre_lim or m_try <= 5:
                    N_total += m_try
                    N_pre += m_try
                    sk_pre = sk_try
                    jumped = True
                    if mode == "amr":
                        mesh, f_mode1, st, _ = _amr_refine_dem(gr, mesh, st, 0.0, Pmax, solver)
                        sk_pre = extract_cts_skeleton(mesh, st.d, origin_pre)
                    log_row("stage1", m_try, sk_pre, repj)
                    if da_step < 0.04:
                        m_jump = min(int(m_try * 2), jump_cap)
                    elif da_step > 0.12:
                        m_jump = max(int(m_try * 0.6), 10)
                    else:
                        m_jump = m_try
                    break
            if mid_snap is not None and mid_rep is not None:
                m_half = sub_steps[0]
                st.restore(mid_snap)
                sk_mid = extract_cts_skeleton(mesh, st.d, origin_pre)
                da_mid = sk_mid.arc - arc_before
                if da_mid <= da_pre_lim or m_half <= 5:
                    N_total += m_half
                    N_pre += m_half
                    sk_pre = sk_mid
                    jumped = True
                    if mode == "amr":
                        mesh, f_mode1, st, _ = _amr_refine_dem(gr, mesh, st, 0.0, Pmax, solver)
                        sk_pre = extract_cts_skeleton(mesh, st.d, origin_pre)
                    log_row("stage1", m_half, sk_pre, mid_rep)
                    if da_mid < 0.04:
                        m_jump = min(int(m_half * 2), jump_cap)
                    elif da_mid > 0.12:
                        m_jump = max(int(m_half * 0.6), 10)
                    else:
                        m_jump = m_half
                    break
                m_try = m_half // 2
                continue
            m_try //= 2
        if not jumped:
            st.restore(snap)
            m_jump = max(m_jump // 2, 10)
            log_row("stage1", 1, sk_pre, rep1)

    _, f_mixed, _ = compile_6hole_cts(gr, beta_deg, P_max_per_B=Pmax)
    solver.zstore.clear()
    solver.zstore_prev.clear()
    tot_s2_it = 0
    max_s2_f = 0.0
    for k in range(1, 11):
        frac = k / 10.0
        f_cur = (1.0 - frac) * f_mode1 + frac * f_mixed
        rep = coupled_step_dem(solver, st, f_cur, accumulate=False, warm_key=("s2", k))
        if not rep.converged:
            raise RuntimeError(f"DEM Stage 2 failed at {k}/10")
        tot_s2_it += rep.stagger_iters
        max_s2_f = max(max_s2_f, rep.force_rel)
    if mode == "amr":
        mesh, f_mixed, st, _ = _amr_refine_dem(gr, mesh, st, beta_deg, Pmax, solver)

    sk_switch = extract_cts_skeleton(mesh, st.d, origin_pre)
    origin_mix = sk_switch.tip
    sk_mix = extract_cts_skeleton(mesh, st.d, origin_mix)
    log_row("stage2", 0, sk_mix, StepReport(True, tot_s2_it, False, max_s2_f, 0.0))

    m_jump = 120
    for _ in range(2):
        rep = run_one_cycle_dem(solver, st, f_mixed, "s3", R_ratio=R_ratio)
        if not rep.converged:
            raise RuntimeError("DEM Stage 3 baseline cycle failed")
        N_total += 1
        N_mixed += 1
        if mode == "amr":
            mesh, f_mixed, st, _ = _amr_refine_dem(gr, mesh, st, beta_deg, Pmax, solver)
        sk_mix = extract_cts_skeleton(mesh, st.d, origin_mix)
        log_row("stage3", 1, sk_mix, rep)
        if sk_mix.arc >= da_mix_target:
            break

    while sk_mix.arc < da_mix_target:
        ae0, ap0 = st.ae.copy(), st.ap.copy()
        rep1 = run_one_cycle_dem(solver, st, f_mixed, "s3", R_ratio=R_ratio)
        if not rep1.converged:
            raise RuntimeError("DEM Stage 3 rate cycle failed")
        N_total += 1
        N_mixed += 1
        sk_mix = extract_cts_skeleton(mesh, st.d, origin_mix)
        if sk_mix.arc >= da_mix_target:
            log_row("stage3", 1, sk_mix, rep1)
            break

        dae_c = np.maximum(st.ae - ae0, 0.0)
        dap_c = np.maximum(st.ap - ap0, 0.0)
        snap = st.copy()
        arc_before = sk_mix.arc
        da_lim = 0.45 if arc_before >= 4.5 else 0.28
        m_try = min(m_jump, jump_cap)
        jumped = False
        while m_try >= 1:
            st.restore(snap)
            n_sub = 2 if (m_try >= 80 and arc_before > 1e-3) else 1
            sub_steps = (m_try // 2, m_try - m_try // 2) if n_sub == 2 else (m_try,)
            ok_sub = True
            repj = rep1
            tot_sub_it = 0
            any_sub_cap = False
            max_sub_f = 0.0
            max_sub_k = 0.0
            mid_snap = None
            mid_rep = None
            for s_idx, djn in enumerate(sub_steps):
                st.ae[:] = st.ae + djn * dae_c
                st.ap[:] = st.ap + djn * dap_c
                repj = coupled_step_dem(solver, st, f_mixed, accumulate=False, warm_key=("s3", 7))
                tot_sub_it += repj.stagger_iters
                any_sub_cap = any_sub_cap or repj.capped
                max_sub_f = max(max_sub_f, repj.force_rel)
                max_sub_k = max(max_sub_k, repj.kkt)
                if not repj.converged:
                    ok_sub = False
                    break
                if n_sub == 2 and s_idx == 0:
                    mid_snap = st.copy()
                    mid_rep = StepReport(True, tot_sub_it, any_sub_cap, max_sub_f, max_sub_k)
            if ok_sub:
                repj = StepReport(True, tot_sub_it, any_sub_cap, max_sub_f, max_sub_k)
                sk_try = extract_cts_skeleton(mesh, st.d, origin_mix)
                da_step = sk_try.arc - arc_before
                if da_step <= da_lim or m_try <= 5:
                    N_total += m_try
                    N_mixed += m_try
                    sk_mix = sk_try
                    jumped = True
                    if mode == "amr":
                        mesh, f_mixed, st, _ = _amr_refine_dem(gr, mesh, st, beta_deg, Pmax, solver)
                        sk_mix = extract_cts_skeleton(mesh, st.d, origin_mix)
                    log_row("stage3", m_try, sk_mix, repj)
                    if da_step < 0.08:
                        m_jump = min(int(m_try * 2), jump_cap)
                    elif da_step > 0.22:
                        m_jump = max(int(m_try * 0.65), 10)
                    else:
                        m_jump = m_try
                    break
            if mid_snap is not None and mid_rep is not None:
                m_half = sub_steps[0]
                st.restore(mid_snap)
                sk_mid = extract_cts_skeleton(mesh, st.d, origin_mix)
                da_mid = sk_mid.arc - arc_before
                if da_mid <= da_lim or m_half <= 5:
                    N_total += m_half
                    N_mixed += m_half
                    sk_mix = sk_mid
                    jumped = True
                    if mode == "amr":
                        mesh, f_mixed, st, _ = _amr_refine_dem(gr, mesh, st, beta_deg, Pmax, solver)
                        sk_mix = extract_cts_skeleton(mesh, st.d, origin_mix)
                    log_row("stage3", m_half, sk_mix, mid_rep)
                    if da_mid < 0.08:
                        m_jump = min(int(m_half * 2), jump_cap)
                    elif da_mid > 0.22:
                        m_jump = max(int(m_half * 0.65), 10)
                    else:
                        m_jump = m_half
                    break
                m_try = m_half // 2
                continue
            m_try //= 2
        if not jumped:
            st.restore(snap)
            m_jump = max(m_jump // 2, 10)
            log_row("stage3", 1, sk_mix, rep1)

    prog_file.close()

    wall_total = time.perf_counter() - t_start
    save_skeleton_csv(sk_mix, out_path / "skeleton_d05.csv")
    save_fields_npz(mesh, st, out_path / "fields_final.npz")

    exp_m = compute_exp_metrics(
        beta_deg,
        np.asarray(sim_N_hist, dtype=np.float64),
        np.asarray(sim_arc_hist, dtype=np.float64),
        sk_mix,
        ref_dir=DEFAULT_REF_DIR,
    )
    peak_vram_gb = (
        torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    )

    summary: Dict[str, Any] = {
        "backend": solver.name,
        "mode": mode,
        "beta_deg": beta_deg,
        "alphaT": alphaT,
        "gc_ratio": gc_ratio,
        "u_dtype": u_dtype,
        "s_dtype": s_dtype,
        "ctam_cfg": {
            "nu": nu,
            "nu_init": nu_init,
            "nu_inner": nu_inner,
            "nu_unload": nu_unload,
            "nd": nd,
            "nd_init": nd_init,
            "tol_u": tol_u,
            "tol_s": tol_s,
            "tau_p": tau_p,
            "tau_g": tau_g,
            "tau_g_s": tau_g_s,
            "q_persist": q_persist,
            "tau_plat": tau_plat,
            "q_u": q_u,
            "kmax": kmax,
        },
        "N_pre": N_pre,
        "N_mixed": N_mixed,
        "N_total": N_total,
        "final_arc_mm": sk_mix.arc,
        "final_chord_mm": sk_mix.chord,
        "tip_xy_mm": [sk_mix.tip[0], sk_mix.tip[1]],
        "origin_mix_mm": [origin_mix[0], origin_mix[1]],
        "angle_1_3_deg": sk_mix.angle_1_3 if math.isfinite(sk_mix.angle_1_3) else None,
        "angle_05_2_deg": sk_mix.angle_05_2 if math.isfinite(sk_mix.angle_05_2) else None,
        "final_nodes": mesh.n_nodes,
        "final_elems": mesh.n_elems,
        "total_capped_blocks": total_capped,
        "u_evals": solver.evals[0],
        "s_evals": solver.evals[1],
        "u_params": solver.uopt.n,
        "s_params": solver.sopt.n,
        "pure_dual_net_dem": True,
        "peak_vram_gb": peak_vram_gb,
        "wall_s": wall_total,
        "timing_breakdown_s": dict(solver.tm),
        **exp_m,
    }

    if cpu_ref_summary is not None and Path(cpu_ref_summary).exists():
        ref_path = Path(cpu_ref_summary)
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        if ref.get("N_mixed", 0) > 0:
            summary["vs_cpu_fe_life_err_pct"] = 100.0 * (N_mixed - ref["N_mixed"]) / ref["N_mixed"]
        if ref.get("wall_s", 0) > 0:
            summary["speedup_vs_cpu_fe"] = ref["wall_s"] / max(wall_total, 1e-9)
        pm, px = compare_skeleton_paths(sk_mix, ref_path.parent / "skeleton_d05.csv")
        if pm is not None:
            summary["vs_cpu_fe_path_mean_mm"] = pm
            summary["vs_cpu_fe_path_max_mm"] = px

    if gpu_ref_summary is not None and Path(gpu_ref_summary).exists():
        gref = json.loads(Path(gpu_ref_summary).read_text(encoding="utf-8"))
        if gref.get("wall_s", 0) > 0:
            summary["speedup_vs_gpu_fe"] = gref["wall_s"] / max(wall_total, 1e-9)

    (out_path / "summary.json").write_text(
        json.dumps(json_sanitize(summary), indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="GH4169 CTS Strict Pure Dual-Network Graph-KAN DEM (CTAM) Runner")
    ap.add_argument("--mode", choices=["fixed", "amr"], default="fixed")
    ap.add_argument("--beta", type=float, default=45.0)
    ap.add_argument("--u-dtype", choices=["float32", "float64"], default="float64")
    ap.add_argument("--s-dtype", choices=["float32", "float64"], default="float32")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--mesh", type=str, default=None)
    ap.add_argument("--fixed-35k", action="store_true")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--da-pre", type=float, default=0.30)
    ap.add_argument("--da-mix", type=float, default=4.30)
    ap.add_argument("--alphaT", type=float, default=2900.0)
    ap.add_argument("--gc-ratio", type=float, default=1.0, help="Mode-II/Mode-I toughness ratio G_{c,II}/G_{c,I} in (0, 1]")
    ap.add_argument("--jump-cap", type=int, default=2500)
    ap.add_argument("--neurons", type=int, default=32)
    ap.add_argument("--mpnn", type=int, default=2)
    ap.add_argument("--nu", type=int, default=300)
    ap.add_argument("--nu-init", type=int, default=4000)
    ap.add_argument("--nu-inner", type=int, default=20)
    ap.add_argument("--nu-unload", type=int, default=100)
    ap.add_argument("--nd", type=int, default=19)
    ap.add_argument("--nd-init", type=int, default=1500)
    ap.add_argument("--tol-u", type=float, default=0.15)
    ap.add_argument("--tol-s", type=float, default=1.0e-4)
    ap.add_argument("--tau-p", type=float, default=1.0e-3)
    ap.add_argument("--tau-g", type=float, default=0.45)
    ap.add_argument("--tau-g-s", type=float, default=0.12)
    ap.add_argument("--q-persist", type=int, default=1)
    ap.add_argument("--tau-plat", type=float, default=0.02)
    ap.add_argument("--q-u", type=int, default=2)
    ap.add_argument("--kmax", type=int, default=40)
    ap.add_argument("--cpu-ref", type=str, default=None)
    ap.add_argument("--gpu-ref", type=str, default=None)
    args = ap.parse_args()

    res = run_cts_dem(
        beta_deg=args.beta,
        mode=args.mode,
        u_dtype=args.u_dtype,
        s_dtype=args.s_dtype,
        mesh_path=args.mesh,
        out_dir=args.out,
        da_pre_target=args.da_pre,
        da_mix_target=args.da_mix,
        alphaT=args.alphaT,
        gc_ratio=args.gc_ratio,
        jump_cap=args.jump_cap,
        fixed_9k8=not args.fixed_35k,
        neurons=args.neurons,
        mpnn=args.mpnn,
        nu=args.nu,
        nu_init=args.nu_init,
        nu_inner=args.nu_inner,
        nu_unload=args.nu_unload,
        nd=args.nd,
        nd_init=args.nd_init,
        tol_u=args.tol_u,
        tol_s=args.tol_s,
        tau_p=args.tau_p,
        tau_g=args.tau_g,
        tau_g_s=args.tau_g_s,
        q_persist=args.q_persist,
        tau_plat=args.tau_plat,
        q_u=args.q_u,
        kmax=args.kmax,
        compile_net=(False if args.no_compile else None),
        cpu_ref_summary=args.cpu_ref,
        gpu_ref_summary=args.gpu_ref,
        verbose=True,
    )
    print("DONE:", json.dumps(json_sanitize(res), indent=2), flush=True)


if __name__ == "__main__":
    main()

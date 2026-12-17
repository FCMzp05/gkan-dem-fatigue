from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("FE_SOLVER", "pardiso")

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

warnings.filterwarnings("ignore")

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
    richard_cts_sif,
    save_skeleton_csv,
)

F64 = torch.float64
SQ2 = math.sqrt(2.0)
INV2 = 1.0 / SQ2
INV6 = 1.0 / math.sqrt(6.0)
KJ = math.sqrt(2.0 / 3.0)

@dataclass(frozen=True)
class VoceAFMaterial:
    E: float = 161000.0
    nu: float = 0.30
    sy0: float = 900.0
    Q: float = 80.0
    b: float = 5.0
    C: float = 12000.0
    gamma: float = 80.0

    @property
    def G(self) -> float:
        return self.E / (2.0 * (1.0 + self.nu))

    @property
    def lam(self) -> float:
        return self.E * self.nu / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu))

    @property
    def K(self) -> float:
        return self.lam + (2.0 / 3.0) * self.G


@dataclass(frozen=True)
class PhaseFieldParams:
    Gc: float = 47.5
    ell: float = 0.40
    kappa: float = 1e-4
    alphaT: float = 2900.0
    chi: float = 0.0
    gc_ratio: float = 1.0

    def __post_init__(self) -> None:
        if self.gc_ratio <= 0.0:
            raise ValueError(f"gc_ratio must be > 0, got {self.gc_ratio}")


def dual_gc_drive_and_dref_np(
    res: Dict[str, np.ndarray], gc_ratio: float = 1.0
) -> Tuple[np.ndarray, np.ndarray]:

    if gc_ratio == 1.0:
        return res["psi_plus"], res["Dref"]
    inv_rho = 1.0 / gc_ratio
    psi_eff = res["psi_I"] + inv_rho * res["psi_II"]
    dref_eff = inv_rho * res["Dref"]
    return psi_eff, dref_eff


GH4169_MAT = VoceAFMaterial()
GH4169_PF = PhaseFieldParams()


def p1_moment2_np(q1: np.ndarray, q2: np.ndarray, q3: np.ndarray) -> np.ndarray:
    s = q1 + q2 + q3
    return (s * s + q1 * q1 + q2 * q2 + q3 * q3) / 12.0


def p1_moment2_torch(q1: torch.Tensor, q2: torch.Tensor, q3: torch.Tensor) -> torch.Tensor:
    s = q1 + q2 + q3
    return (s * s + q1 * q1 + q2 * q2 + q3 * q3) / 12.0


def fatigue_f_np(alpha: np.ndarray, alphaT: float) -> np.ndarray:
    r = alphaT / (alphaT + np.maximum(alpha, 0.0))
    return r * r


def fatigue_f_torch(alpha: torch.Tensor, alphaT: float) -> torch.Tensor:
    r = alphaT / (alphaT + torch.clamp(alpha, min=0.0))
    return r * r


def _dev3_np(m0, m1, m2, m3):
    return (m0 - m1) * INV2, (m0 + m1 - 2.0 * m2) * INV6, m3


def _lift3_np(z0, z1, z2):
    return z0 * INV2 + z1 * INV6, -z0 * INV2 + z1 * INV6, -2.0 * z1 * INV6, z2


def constitutive_voce_af_amor_np(
    eps: np.ndarray,
    ep0: np.ndarray,
    p0: np.ndarray,
    a0: np.ndarray,
    ge: np.ndarray,
    mat: VoceAFMaterial = GH4169_MAT,
    need_tangent: bool = True,
) -> Dict[str, np.ndarray]:

    ne = eps.shape[0]
    G, K = mat.G, mat.K
    sy0, Q, b, C, gam = mat.sy0, mat.Q, mat.b, mat.C, mat.gamma

    et0 = eps[:, 0] - ep0[:, 0]
    et1 = eps[:, 1] - ep0[:, 1]
    et2 = -ep0[:, 3]
    et3 = SQ2 * (eps[:, 2] - ep0[:, 2])

    ds0, ds1, ds2 = _dev3_np(et0, et1, et2, et3)
    ds0 = 2.0 * G * ds0
    ds1 = 2.0 * G * ds1
    ds2 = 2.0 * G * ds2

    X00, X01, X02 = _dev3_np(a0[:, 0], a0[:, 1], a0[:, 3], SQ2 * a0[:, 2])

    xi0_0, xi0_1, xi0_2 = ds0 - X00, ds1 - X01, ds2 - X02
    nrm0 = np.sqrt(xi0_0 * xi0_0 + xi0_1 * xi0_1 + xi0_2 * xi0_2)
    R0 = Q * (1.0 - np.exp(-b * p0))
    f_tr = nrm0 / KJ - (sy0 + R0)
    act = f_tr > 0.0

    ep_new = ep0.copy()
    p_new = p0.copy()
    a_new = a0.copy()
    dp_all = np.zeros(ne, dtype=np.float64)
    Dref = np.zeros(ne, dtype=np.float64)

    idx = np.nonzero(act)[0]
    if idx.size > 0:
        ds0_a, ds1_a, ds2_a = ds0[idx], ds1[idx], ds2[idx]
        X0_a, X1_a, X2_a = X00[idx], X01[idx], X02[idx]
        p0_a = p0[idx]
        dR0 = b * Q * np.exp(-b * p0_a)
        dp = np.maximum(f_tr[idx] / (3.0 * G + C + dR0), 0.0)
        for _ in range(40):
            den = 1.0 + gam * dp
            inv_den = 1.0 / den
            xi0 = ds0_a - X0_a * inv_den
            xi1 = ds1_a - X1_a * inv_den
            xi2 = ds2_a - X2_a * inv_den
            nrm = np.sqrt(xi0 * xi0 + xi1 * xi1 + xi2 * xi2)
            nrm_safe = np.maximum(nrm, 1e-30)
            n0, n1, n2 = xi0 / nrm_safe, xi1 / nrm_safe, xi2 / nrm_safe
            eb = np.exp(-b * (p0_a + dp))
            R = Q * (1.0 - eb)
            dR = b * Q * eb
            val = nrm / KJ - (3.0 * G + C * inv_den) * dp - sy0 - R
            nx = n0 * X0_a + n1 * X1_a + n2 * X2_a
            slope = (
                3.0 * G
                + C * inv_den * inv_den
                + dR
                - gam * nx / (KJ * den * den)
            )
            step = val / slope
            dp = np.maximum(dp + step, 0.0)
            if np.max(np.abs(val)) <= 1e-13 * (sy0 + 1.0) and np.max(np.abs(step)) <= 1e-14:
                break

        den = 1.0 + gam * dp
        inv_den = 1.0 / den
        xi0 = ds0_a - X0_a * inv_den
        xi1 = ds1_a - X1_a * inv_den
        xi2 = ds2_a - X2_a * inv_den
        nrm = np.sqrt(xi0 * xi0 + xi1 * xi1 + xi2 * xi2)
        nrm_safe = np.maximum(nrm, 1e-30)
        n0, n1, n2 = xi0 / nrm_safe, xi1 / nrm_safe, xi2 / nrm_safe
        eb = np.exp(-b * (p0_a + dp))
        R1 = Q * (1.0 - eb)
        dR1 = b * Q * eb
        nx = n0 * X0_a + n1 * X1_a + n2 * X2_a
        slope = 3.0 * G + C * inv_den * inv_den + dR1 - gam * nx / (KJ * den * den)

        z0 = (dp / KJ) * n0
        z1 = (dp / KJ) * n1
        z2 = (dp / KJ) * n2
        dm0, dm1, _, dm3 = _lift3_np(z0, z1, z2)
        ep11_n = ep0[idx, 0] + dm0
        ep22_n = ep0[idx, 1] + dm1
        ep12_n = ep0[idx, 2] + dm3 * INV2
        ep_new[idx, 0] = ep11_n
        ep_new[idx, 1] = ep22_n
        ep_new[idx, 2] = ep12_n
        ep_new[idx, 3] = -(ep11_n + ep22_n)
        p_new[idx] = p0_a + dp
        dp_all[idx] = dp

        Xn0 = (X0_a + (2.0 / 3.0) * C * z0) * inv_den
        Xn1 = (X1_a + (2.0 / 3.0) * C * z1) * inv_den
        Xn2 = (X2_a + (2.0 / 3.0) * C * z2) * inv_den
        am0, am1, _, am3 = _lift3_np(Xn0, Xn1, Xn2)
        a_new[idx, 0] = am0
        a_new[idx, 1] = am1
        a_new[idx, 2] = am3 * INV2
        a_new[idx, 3] = -(am0 + am1)

        rbar = 0.5 * (R0[idx] + R1)
        xb0 = 0.5 * (X0_a + Xn0)
        xb1 = 0.5 * (X1_a + Xn1)
        xb2 = 0.5 * (X2_a + Xn2)
        xb_n2 = xb0 * xb0 + xb1 * xb1 + xb2 * xb2
        iso_t = (rbar * rbar / Q) if Q > 0.0 else 0.0
        kin_t = (gam * xb_n2 / ((2.0 / 3.0) * C)) if C > 0.0 else 0.0
        Dref[idx] = (sy0 + iso_t + kin_t) * dp

    ee0 = eps[:, 0] - ep_new[:, 0]
    ee1 = eps[:, 1] - ep_new[:, 1]
    ee2 = -ep_new[:, 3]
    ee3 = SQ2 * (eps[:, 2] - ep_new[:, 2])

    tr = ee0 + ee1 + ee2
    tr_p = np.maximum(tr, 0.0)
    tr_m = np.minimum(tr, 0.0)
    dev0, dev1, dev2 = _dev3_np(ee0, ee1, ee2, ee3)
    dev_n2 = dev0 * dev0 + dev1 * dev1 + dev2 * dev2
    dm0, dm1, _, dm3 = _lift3_np(dev0, dev1, dev2)

    hyd = K * (ge * tr_p + tr_m)
    s11 = 2.0 * G * ge * dm0 + hyd
    s22 = 2.0 * G * ge * dm1 + hyd
    s12 = (2.0 * G * ge * dm3) * INV2
    stress = np.stack([s11, s22, s12], axis=1)

    psi_I = 0.5 * K * tr_p * tr_p
    psi_II = G * dev_n2
    psi_plus = psi_I + psi_II
    psi_minus = 0.5 * K * tr_m * tr_m

    out: Dict[str, np.ndarray] = {
        "stress": stress,
        "psi_plus": psi_plus,
        "psi_I": psi_I,
        "psi_II": psi_II,
        "psi_minus": psi_minus,
        "ep": ep_new,
        "p": p_new,
        "a": a_new,
        "dp": dp_all,
        "Dref": Dref,
    }

    if need_tangent:
        kvol = np.where(tr > 0.0, ge, np.where(tr < 0.0, 1.0, 0.5 * (ge + 1.0)))
        D = np.empty((ne, 3, 3), dtype=np.float64)
        perts = (
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, INV2),
        )
        for j, (de0, de1, de2, de3) in enumerate(perts):
            dee0 = np.full(ne, de0, dtype=np.float64)
            dee1 = np.full(ne, de1, dtype=np.float64)
            dee2 = np.full(ne, de2, dtype=np.float64)
            dee3 = np.full(ne, de3, dtype=np.float64)
            if idx.size > 0:
                dsd0, dsd1, dsd2 = _dev3_np(de0, de1, de2, de3)
                dsd0 *= 2.0 * G
                dsd1 *= 2.0 * G
                dsd2 *= 2.0 * G
                ddp = (n0 * dsd0 + n1 * dsd1 + n2 * dsd2) / (KJ * slope)
                c_x = gam * ddp * inv_den * inv_den
                dxi0 = dsd0 + c_x * X0_a
                dxi1 = dsd1 + c_x * X1_a
                dxi2 = dsd2 + c_x * X2_a
                ndxi = n0 * dxi0 + n1 * dxi1 + n2 * dxi2
                dn0 = (dxi0 - ndxi * n0) / nrm_safe
                dn1 = (dxi1 - ndxi * n1) / nrm_safe
                dn2 = (dxi2 - ndxi * n2) / nrm_safe
                dz0 = (ddp * n0 + dp * dn0) / KJ
                dz1 = (ddp * n1 + dp * dn1) / KJ
                dz2 = (ddp * n2 + dp * dn2) / KJ
                ld0, ld1, ld2, ld3 = _lift3_np(dz0, dz1, dz2)
                dee0[idx] -= ld0
                dee1[idx] -= ld1
                dee2[idx] -= ld2
                dee3[idx] -= ld3
            dtr = dee0 + dee1 + dee2
            dd0, dd1, dd2 = _dev3_np(dee0, dee1, dee2, dee3)
            lm0, lm1, _, lm3 = _lift3_np(dd0, dd1, dd2)
            dhyd = K * kvol * dtr
            D[:, 0, j] = 2.0 * G * ge * lm0 + dhyd
            D[:, 1, j] = 2.0 * G * ge * lm1 + dhyd
            D[:, 2, j] = (2.0 * G * ge * lm3) * INV2
        out["D"] = D
    return out


def constitutive_voce_af_amor_torch(
    eps: torch.Tensor,
    ep0: torch.Tensor,
    p0: torch.Tensor,
    a0: torch.Tensor,
    ge: torch.Tensor,
    mat: VoceAFMaterial = GH4169_MAT,
    need_tangent: bool = True,
    newton: int = 18,
) -> Dict[str, torch.Tensor]:

    ne = eps.shape[0]
    dev = eps.device
    G, K = mat.G, mat.K
    sy0, Q, b, C, gam = mat.sy0, mat.Q, mat.b, mat.C, mat.gamma

    et0 = eps[:, 0] - ep0[:, 0]
    et1 = eps[:, 1] - ep0[:, 1]
    et2 = -ep0[:, 3]
    et3 = SQ2 * (eps[:, 2] - ep0[:, 2])

    ds0 = 2.0 * G * ((et0 - et1) * INV2)
    ds1 = 2.0 * G * ((et0 + et1 - 2.0 * et2) * INV6)
    ds2 = 2.0 * G * et3

    X00 = (a0[:, 0] - a0[:, 1]) * INV2
    X01 = (a0[:, 0] + a0[:, 1] - 2.0 * a0[:, 3]) * INV6
    X02 = SQ2 * a0[:, 2]

    xi0_0, xi0_1, xi0_2 = ds0 - X00, ds1 - X01, ds2 - X02
    nrm0 = torch.sqrt((xi0_0 * xi0_0 + xi0_1 * xi0_1 + xi0_2 * xi0_2).clamp_min(0.0))
    R0 = Q * (1.0 - torch.exp(-b * p0))
    f_tr = nrm0 / KJ - (sy0 + R0)
    act = f_tr > 0.0

    dR0 = b * Q * torch.exp(-b * p0)
    dp = torch.where(act, (f_tr / (3.0 * G + C + dR0)).clamp_min(0.0), torch.zeros_like(p0))
    for _ in range(newton):
        den = 1.0 + gam * dp
        inv_den = 1.0 / den
        xi0 = ds0 - X00 * inv_den
        xi1 = ds1 - X01 * inv_den
        xi2 = ds2 - X02 * inv_den
        nrm = torch.sqrt((xi0 * xi0 + xi1 * xi1 + xi2 * xi2).clamp_min(0.0))
        nrm_s = nrm.clamp_min(1e-30)
        n0, n1, n2 = xi0 / nrm_s, xi1 / nrm_s, xi2 / nrm_s
        eb = torch.exp(-b * (p0 + dp))
        R = Q * (1.0 - eb)
        dR = b * Q * eb
        val = nrm / KJ - (3.0 * G + C * inv_den) * dp - sy0 - R
        nx = n0 * X00 + n1 * X01 + n2 * X02
        slope = 3.0 * G + C * inv_den * inv_den + dR - gam * nx / (KJ * den * den)
        dp_cand = (dp + val / slope).clamp_min(0.0)
        dp = torch.where(act, dp_cand, torch.zeros_like(dp))

    den = 1.0 + gam * dp
    inv_den = 1.0 / den
    xi0 = ds0 - X00 * inv_den
    xi1 = ds1 - X01 * inv_den
    xi2 = ds2 - X02 * inv_den
    nrm = torch.sqrt((xi0 * xi0 + xi1 * xi1 + xi2 * xi2).clamp_min(0.0))
    nrm_s = nrm.clamp_min(1e-30)
    n0, n1, n2 = xi0 / nrm_s, xi1 / nrm_s, xi2 / nrm_s
    eb = torch.exp(-b * (p0 + dp))
    R1 = Q * (1.0 - eb)
    dR1 = b * Q * eb
    nx = n0 * X00 + n1 * X01 + n2 * X02
    slope = 3.0 * G + C * inv_den * inv_den + dR1 - gam * nx / (KJ * den * den)

    z0 = (dp / KJ) * n0
    z1 = (dp / KJ) * n1
    z2 = (dp / KJ) * n2
    dm0 = z0 * INV2 + z1 * INV6
    dm1 = -z0 * INV2 + z1 * INV6
    dm3 = z2

    ep11_n = torch.where(act, ep0[:, 0] + dm0, ep0[:, 0])
    ep22_n = torch.where(act, ep0[:, 1] + dm1, ep0[:, 1])
    ep12_n = torch.where(act, ep0[:, 2] + dm3 * INV2, ep0[:, 2])
    ep33_n = torch.where(act, -(ep11_n + ep22_n), ep0[:, 3])
    ep_new = torch.stack([ep11_n, ep22_n, ep12_n, ep33_n], dim=1)
    p_new = torch.where(act, p0 + dp, p0)

    Xn0 = (X00 + (2.0 / 3.0) * C * z0) * inv_den
    Xn1 = (X01 + (2.0 / 3.0) * C * z1) * inv_den
    Xn2 = (X02 + (2.0 / 3.0) * C * z2) * inv_den
    am0 = Xn0 * INV2 + Xn1 * INV6
    am1 = -Xn0 * INV2 + Xn1 * INV6
    am3 = Xn2
    a11_n = torch.where(act, am0, a0[:, 0])
    a22_n = torch.where(act, am1, a0[:, 1])
    a12_n = torch.where(act, am3 * INV2, a0[:, 2])
    a33_n = torch.where(act, -(a11_n + a22_n), a0[:, 3])
    a_new = torch.stack([a11_n, a22_n, a12_n, a33_n], dim=1)

    rbar = 0.5 * (R0 + R1)
    xb0 = 0.5 * (X00 + Xn0)
    xb1 = 0.5 * (X01 + Xn1)
    xb2 = 0.5 * (X02 + Xn2)
    xb_n2 = xb0 * xb0 + xb1 * xb1 + xb2 * xb2
    iso_t = (rbar * rbar / Q) if Q > 0.0 else 0.0
    kin_t = (gam * xb_n2 / ((2.0 / 3.0) * C)) if C > 0.0 else 0.0
    Dref = torch.where(act, (sy0 + iso_t + kin_t) * dp, torch.zeros_like(p0))

    ee0 = eps[:, 0] - ep11_n
    ee1 = eps[:, 1] - ep22_n
    ee2 = -ep33_n
    ee3 = SQ2 * (eps[:, 2] - ep12_n)

    tr = ee0 + ee1 + ee2
    tr_p = tr.clamp_min(0.0)
    tr_m = tr.clamp_max(0.0)
    dev0 = (ee0 - ee1) * INV2
    dev1 = (ee0 + ee1 - 2.0 * ee2) * INV6
    dev2 = ee3
    dev_n2 = dev0 * dev0 + dev1 * dev1 + dev2 * dev2
    lm0 = dev0 * INV2 + dev1 * INV6
    lm1 = -dev0 * INV2 + dev1 * INV6
    lm3 = dev2

    hyd = K * (ge * tr_p + tr_m)
    s11 = 2.0 * G * ge * lm0 + hyd
    s22 = 2.0 * G * ge * lm1 + hyd
    s12 = (2.0 * G * ge * lm3) * INV2
    stress = torch.stack([s11, s22, s12], dim=1)

    psi_I = 0.5 * K * tr_p * tr_p
    psi_II = G * dev_n2
    psi_plus = psi_I + psi_II
    psi_minus = 0.5 * K * tr_m * tr_m

    out: Dict[str, torch.Tensor] = {
        "stress": stress,
        "psi_plus": psi_plus,
        "psi_I": psi_I,
        "psi_II": psi_II,
        "psi_minus": psi_minus,
        "ep": ep_new,
        "p": p_new,
        "a": a_new,
        "dp": dp,
        "Dref": Dref,
        "X0": torch.stack([X00, X01, X02], dim=1),
        "dep_m": torch.stack([dm0, dm1, -(dm0 + dm1), dm3], dim=1),
    }

    if need_tangent:
        kvol = torch.where(tr > 0.0, ge, torch.where(tr < 0.0, torch.ones_like(ge), 0.5 * (ge + 1.0)))
        D = torch.empty((ne, 3, 3), dtype=F64, device=dev)
        act_f = act.to(F64)
        perts = (
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, INV2),
        )
        for j, (de0, de1, de2, de3) in enumerate(perts):
            dsd0 = 2.0 * G * ((de0 - de1) * INV2)
            dsd1 = 2.0 * G * ((de0 + de1 - 2.0 * de2) * INV6)
            dsd2 = 2.0 * G * de3
            ddp = (n0 * dsd0 + n1 * dsd1 + n2 * dsd2) / (KJ * slope)
            c_x = gam * ddp * inv_den * inv_den
            dxi0 = dsd0 + c_x * X00
            dxi1 = dsd1 + c_x * X01
            dxi2 = dsd2 + c_x * X02
            ndxi = n0 * dxi0 + n1 * dxi1 + n2 * dxi2
            dn0 = (dxi0 - ndxi * n0) / nrm_s
            dn1 = (dxi1 - ndxi * n1) / nrm_s
            dn2 = (dxi2 - ndxi * n2) / nrm_s
            dz0 = (ddp * n0 + dp * dn0) / KJ
            dz1 = (ddp * n1 + dp * dn1) / KJ
            dz2 = (ddp * n2 + dp * dn2) / KJ
            ld0 = dz0 * INV2 + dz1 * INV6
            ld1 = -dz0 * INV2 + dz1 * INV6
            ld2 = -2.0 * dz1 * INV6
            ld3 = dz2
            dee0 = de0 - act_f * ld0
            dee1 = de1 - act_f * ld1
            dee2 = de2 - act_f * ld2
            dee3 = de3 - act_f * ld3
            dtr = dee0 + dee1 + dee2
            dd0 = (dee0 - dee1) * INV2
            dd1 = (dee0 + dee1 - 2.0 * dee2) * INV6
            dd2 = dee3
            tm0 = dd0 * INV2 + dd1 * INV6
            tm1 = -dd0 * INV2 + dd1 * INV6
            tm3 = dd2
            dhyd = K * kvol * dtr
            D[:, 0, j] = 2.0 * G * ge * tm0 + dhyd
            D[:, 1, j] = 2.0 * G * ge * tm1 + dhyd
            D[:, 2, j] = (2.0 * G * ge * tm3) * INV2
        out["D"] = D
    return out


@dataclass
class CTSState:
    u: np.ndarray
    d: np.ndarray
    d_old: np.ndarray
    ep: np.ndarray
    p: np.ndarray
    a: np.ndarray
    ae: np.ndarray
    ap: np.ndarray
    psi_prev: np.ndarray
    H: np.ndarray

    @classmethod
    def zeros(cls, mesh: P1Mesh) -> "CTSState":
        nn, ne = mesh.n_nodes, mesh.n_elems
        return cls(
            u=np.zeros(2 * nn, dtype=np.float64),
            d=np.zeros(nn, dtype=np.float64),
            d_old=np.zeros(nn, dtype=np.float64),
            ep=np.zeros((ne, 4), dtype=np.float64),
            p=np.zeros(ne, dtype=np.float64),
            a=np.zeros((ne, 4), dtype=np.float64),
            ae=np.zeros(ne, dtype=np.float64),
            ap=np.zeros(ne, dtype=np.float64),
            psi_prev=np.zeros(ne, dtype=np.float64),
            H=np.zeros(ne, dtype=np.float64),
        )

    def copy(self) -> "CTSState":
        return CTSState(
            u=self.u.copy(),
            d=self.d.copy(),
            d_old=self.d_old.copy(),
            ep=self.ep.copy(),
            p=self.p.copy(),
            a=self.a.copy(),
            ae=self.ae.copy(),
            ap=self.ap.copy(),
            psi_prev=self.psi_prev.copy(),
            H=self.H.copy(),
        )

    def restore(self, snap: "CTSState") -> None:
        self.u[:] = snap.u
        self.d[:] = snap.d
        self.d_old[:] = snap.d_old
        self.ep[:] = snap.ep
        self.p[:] = snap.p
        self.a[:] = snap.a
        self.ae[:] = snap.ae
        self.ap[:] = snap.ap
        self.psi_prev[:] = snap.psi_prev
        self.H[:] = snap.H


def transfer_state_nvb(
    gr: NVBGrid, old_mesh: P1Mesh, new_mesh: P1Mesh, st: CTSState
) -> CTSState:

    u2 = st.u.reshape(-1, 2)
    u_new = gr.transfer_nodal(u2).reshape(-1)
    u_new[new_mesh.fixed_u] = 0.0
    d_new = np.clip(gr.transfer_nodal(st.d), 0.0, 1.0)
    dold_new = np.clip(gr.transfer_nodal(st.d_old), 0.0, 1.0)
    d_new = np.maximum(d_new, dold_new)
    return CTSState(
        u=u_new,
        d=d_new,
        d_old=dold_new,
        ep=gr.transfer_active_cells(old_mesh.keys, new_mesh.keys, st.ep),
        p=gr.transfer_active_cells(old_mesh.keys, new_mesh.keys, st.p),
        a=gr.transfer_active_cells(old_mesh.keys, new_mesh.keys, st.a),
        ae=gr.transfer_active_cells(old_mesh.keys, new_mesh.keys, st.ae),
        ap=gr.transfer_active_cells(old_mesh.keys, new_mesh.keys, st.ap),
        psi_prev=gr.transfer_active_cells(old_mesh.keys, new_mesh.keys, st.psi_prev),
        H=gr.transfer_active_cells(old_mesh.keys, new_mesh.keys, st.H),
    )


def extrapolate_scalar_state(
    v_prev: np.ndarray,
    v_curr: np.ndarray,
    m: int,
    cap_ratio: float = 0.65,
    floor: float = 0.0,
) -> np.ndarray:

    dv = np.maximum(v_curr - v_prev, 0.0)
    v_next = v_curr + m * dv
    if cap_ratio > 0.0:
        cap = np.maximum(v_curr * (1.0 + cap_ratio), v_curr + floor)
        v_next = np.minimum(v_next, cap)
    return v_next


def _csr_pattern(rows: np.ndarray, cols: np.ndarray, n: int, mask: Optional[np.ndarray] = None):
    if mask is None:
        mask = np.ones(len(rows), dtype=bool)
    r_m = rows[mask].astype(np.int64)
    c_m = cols[mask].astype(np.int64)
    key = r_m * n + c_m
    uniq, inv = np.unique(key, return_inverse=True)
    ur = uniq // n
    uc = uniq % n
    indptr = np.searchsorted(ur, np.arange(n + 1, dtype=np.int64))
    return indptr.astype(np.int64), uc.astype(np.int64), inv.astype(np.int64), np.flatnonzero(mask)


def _compute_strain_np(mesh: P1Mesh, u: np.ndarray) -> np.ndarray:
    sd = mesh.sd
    ux = u[2 * sd]
    uy = u[2 * sd + 1]
    e11 = np.sum(mesh.gx * ux, axis=1)
    e22 = np.sum(mesh.gy * uy, axis=1)
    e12 = 0.5 * (np.sum(mesh.gy * ux, axis=1) + np.sum(mesh.gx * uy, axis=1))
    return np.stack([e11, e22, e12], axis=1)


def _element_ge_np(mesh: P1Mesh, d: np.ndarray, kappa: float) -> np.ndarray:
    q = 1.0 - d[mesh.sd]
    return kappa + p1_moment2_np(q[:, 0], q[:, 1], q[:, 2])


def _element_wd_np(mesh: P1Mesh, d_lo: np.ndarray) -> np.ndarray:
    q = 1.0 - d_lo[mesh.sd]
    return p1_moment2_np(q[:, 0], q[:, 1], q[:, 2])


class CTSCPUSolver:


    def __init__(
        self,
        mesh: P1Mesh,
        mat: VoceAFMaterial = GH4169_MAT,
        pf: PhaseFieldParams = GH4169_PF,
    ):
        self.mesh = mesh
        self.mat = mat
        self.pf = pf
        self.name = "cpu_fe"

        try:
            from pypardiso import PyPardisoSolver
            self._has_pardiso = True
            self._PyPardisoSolver = PyPardisoSolver
        except Exception:
            self._has_pardiso = False
            self._PyPardisoSolver = None

        self.tm = dict(assemble=0.0, residual=0.0, factor_solve=0.0, s_solve=0.0, plan=0.0)
        self._u_pardiso = None
        self._u_lu_mat = None
        self._s_pardiso = None
        self._build_patterns(mesh)

    def _build_patterns(self, mesh: P1Mesh) -> None:
        self.mesh = mesh
        nn, ne = mesh.n_nodes, mesh.n_elems
        sd = mesh.sd
        dofs = np.stack(
            [2 * sd[:, 0], 2 * sd[:, 0] + 1, 2 * sd[:, 1], 2 * sd[:, 1] + 1, 2 * sd[:, 2], 2 * sd[:, 2] + 1],
            axis=1,
        )
        self.dofs = dofs
        B = np.zeros((ne, 3, 6), dtype=np.float64)
        for a in range(3):
            B[:, 0, 2 * a] = mesh.gx[:, a]
            B[:, 1, 2 * a + 1] = mesh.gy[:, a]
            B[:, 2, 2 * a] = mesh.gy[:, a]
            B[:, 2, 2 * a + 1] = mesh.gx[:, a]
        self.B = B
        self.Bt = np.ascontiguousarray(B.transpose(0, 2, 1))

        nf = mesh.free_u.size
        self.nf = nf
        g2f = np.full(2 * nn, -1, dtype=np.int64)
        g2f[mesh.free_u] = np.arange(nf, dtype=np.int64)
        self.g2f = g2f
        fdofs = g2f[dofs]
        rows = np.repeat(fdofs, 6, axis=1).ravel()
        cols = np.tile(fdofs, (1, 6)).ravel()
        mask = (rows >= 0) & (cols >= 0)
        ip, ix, inv, sel = _csr_pattern(rows, cols, nf, mask)
        self.u_ip, self.u_ix, self.u_inv, self.u_sel = ip, ix, inv, sel
        self.u_nnz = ix.size

        Me_unit = np.array([[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]], dtype=np.float64) / 12.0
        self.Me = mesh.area[:, None, None] * Me_unit[None, :, :]
        self.Ke = mesh.area[:, None, None] * (
            mesh.gx[:, :, None] * mesh.gx[:, None, :] + mesh.gy[:, :, None] * mesh.gy[:, None, :]
        )
        sr = np.repeat(sd, 3, axis=1).ravel()
        sc = np.tile(sd, (1, 3)).ravel()
        sip, six, sinv, _ = _csr_pattern(sr, sc, nn)
        self.s_ip, self.s_ix, self.s_inv = sip, six, sinv
        self.s_nnz = six.size
        self.s_row_full = np.repeat(np.arange(nn, dtype=np.int64), np.diff(sip))
        self.s_diag = np.nonzero(self.s_row_full == six)[0]

        if self._u_pardiso is not None:
            try:
                self._u_pardiso.free_memory(everything=True)
            except Exception:
                pass
            self._u_pardiso = None
        if self._s_pardiso is not None:
            try:
                self._s_pardiso.free_memory(everything=True)
            except Exception:
                pass
            self._s_pardiso = None
        if self._has_pardiso:
            self._u_pardiso = self._PyPardisoSolver(mtype=11)
            self._s_pardiso = self._PyPardisoSolver(mtype=11)

    def reset_mesh(self, mesh: P1Mesh) -> None:
        self._build_patterns(mesh)

    def _assemble_fint_and_K(
        self, u: np.ndarray, ge: np.ndarray, st: CTSState, need_K: bool = True
    ) -> Tuple[np.ndarray, Optional[sp.csr_matrix], Dict[str, np.ndarray]]:
        t0 = time.perf_counter()
        eps = _compute_strain_np(self.mesh, u)
        res = constitutive_voce_af_amor_np(eps, st.ep, st.p, st.a, ge, self.mat, need_tangent=need_K)
        sig = res["stress"]
        fe = self.mesh.area[:, None] * np.einsum("eij,ej->ei", self.Bt, sig)
        f_int = np.bincount(self.dofs.ravel(), weights=fe.ravel(), minlength=2 * self.mesh.n_nodes)
        if not need_K:
            self.tm["residual"] += time.perf_counter() - t0
            return f_int, None, res
        DB = np.einsum("eij,ejk->eik", res["D"], self.B)
        Ke = self.mesh.area[:, None, None] * np.einsum("eij,ejk->eik", self.Bt, DB)
        vals = np.bincount(self.u_inv, weights=Ke.ravel()[self.u_sel], minlength=self.u_nnz)
        K = sp.csr_matrix((vals, self.u_ix, self.u_ip), shape=(self.nf, self.nf))
        self.tm["assemble"] += time.perf_counter() - t0
        return f_int, K, res

    def _solve_linear_u(self, K: sp.csr_matrix, rhs: np.ndarray, reuse_lu: bool = False) -> np.ndarray:
        t0 = time.perf_counter()
        if self._has_pardiso and self._u_pardiso is not None:
            if not reuse_lu:
                self._u_pardiso.factorize(K)
                self._u_lu_mat = K
            x = self._u_pardiso.solve(self._u_lu_mat if reuse_lu else K, rhs)
        else:
            x = spla.spsolve(K, rhs)
        self.tm["factor_solve"] += time.perf_counter() - t0
        return np.asarray(x, dtype=np.float64)

    def solve_mechanics(
        self,
        st: CTSState,
        d_cur: np.ndarray,
        f_ext: np.ndarray,
        tol: float = 1e-8,
        max_iter: int = 25,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray], float, bool]:

        ge = _element_ge_np(self.mesh, d_cur, self.pf.kappa)
        free = self.mesh.free_u
        u = st.u.copy()
        u[self.mesh.fixed_u] = 0.0
        f_scale = max(float(np.linalg.norm(f_ext[free])), 1.0)

        f_int, K, res = self._assemble_fint_and_K(u, ge, st, need_K=True)
        r = f_ext[free] - f_int[free]
        rnrm = float(np.linalg.norm(r))
        rel = rnrm / f_scale
        if rel <= tol:
            return u, res, rel, True

        for it in range(max_iter):
            try:
                du = self._solve_linear_u(K, r, reuse_lu=False)
            except Exception:
                K_reg = K + 1e-6 * sp.eye(self.nf, format="csr")
                du = self._solve_linear_u(K_reg, r, reuse_lu=False)

            if not np.all(np.isfinite(du)):
                return u, res, rel, False

            def _try_dir(step_vec: np.ndarray, trials: int = 16):
                nonlocal u, f_int, res, rel
                if not np.all(np.isfinite(step_vec)):
                    return False
                alpha = 1.0
                b_rel, b_u, b_res, b_fint = rel, u, res, f_int
                for _ls in range(trials):
                    u_try = u.copy()
                    u_try[free] += alpha * step_vec
                    f_try, _, res_try = self._assemble_fint_and_K(u_try, ge, st, need_K=False)
                    r_try = f_ext[free] - f_try[free]
                    rel_try = float(np.linalg.norm(r_try)) / f_scale
                    if rel_try < b_rel:
                        b_rel, b_u, b_res, b_fint = rel_try, u_try, res_try, f_try
                    if rel_try <= (1.0 - 1e-4 * alpha) * rel or rel_try <= tol:
                        u, f_int, res, rel = u_try, f_try, res_try, rel_try
                        return True
                    alpha *= 0.5
                if b_rel < 0.9999 * rel:
                    u, f_int, res, rel = b_u, b_fint, b_res, b_rel
                    return True
                return False

            accepted = _try_dir(du, trials=16)

            if not accepted:
                k_diag = K.diagonal()
                scale = max(float(np.max(np.abs(k_diag))) if k_diag.size else 1.0, 1.0)
                eye_nf = sp.eye(self.nf, format="csr")
                for damping in (1e-8, 1e-6, 1e-4, 1e-3, 1e-2):
                    try:
                        du_d = self._solve_linear_u(K + (damping * scale) * eye_nf, r, reuse_lu=False)
                    except Exception:
                        continue
                    if _try_dir(du_d, trials=20):
                        accepted = True
                        break

            if not accepted:
                return u, res, rel, False

            if rel <= tol:
                return u, res, rel, True

            _, K, res = self._assemble_fint_and_K(u, ge, st, need_K=True)
            r = f_ext[free] - f_int[free]

        return u, res, rel, (rel <= tol)

    def solve_phase(
        self,
        drive: np.ndarray,
        fdeg: np.ndarray,
        d_lo: np.ndarray,
        d_init: np.ndarray,
        kkt_tol: float = 1e-12,
        max_pdas: int = 35,
    ) -> Tuple[np.ndarray, float]:

        t0 = time.perf_counter()
        nn = self.mesh.n_nodes
        ac = (self.pf.Gc / self.pf.ell) * fdeg
        bc = (self.pf.Gc * self.pf.ell) * fdeg

        He = (2.0 * drive + ac)[:, None, None] * self.Me + bc[:, None, None] * self.Ke
        vals = np.bincount(self.s_inv, weights=He.ravel(), minlength=self.s_nnz)
        H = sp.csr_matrix((vals, self.s_ix, self.s_ip), shape=(nn, nn))

        b_e = (2.0 * drive * self.mesh.area / 3.0)[:, None] * np.ones((1, 3), dtype=np.float64)
        rhs = np.bincount(self.mesh.sd.ravel(), weights=b_e.ravel(), minlength=nn)

        d = np.clip(np.maximum(d_init, d_lo), 0.0, 1.0)
        diag_pos = np.maximum(vals[self.s_diag], 1e-30)

        def _box_kkt(dv: np.ndarray, gv: np.ndarray) -> float:
            pg = np.clip(-gv / diag_pos, d_lo - dv, 1.0 - dv)
            return float(np.max(np.abs(pg)))

        def _phase_energy(dv: np.ndarray) -> float:
            return 0.5 * float(np.dot(dv, H @ dv)) - float(np.dot(rhs, dv))

        grad = H @ d - rhs
        kkt = _box_kkt(d, grad)
        if kkt <= kkt_tol:
            self.tm["s_solve"] += time.perf_counter() - t0
            return d, kkt

        E_cur = _phase_energy(d)
        for _ in range(max(max_pdas, 40)):
            z = d - grad / diag_pos
            act_lo = z <= d_lo
            act_hi = z >= 1.0
            act = act_lo | act_hi
            d_bc = np.where(act_lo, d_lo, np.where(act_hi, 1.0, 0.0))
            if np.all(act):
                d_cand = d_bc
            else:
                rhs_mod = rhs - H @ d_bc
                rhs_mod[act] = d_bc[act]
                mask_zero = act[self.s_row_full] | act[self.s_ix]
                v_mod = np.where(mask_zero, 0.0, vals)
                v_mod[self.s_diag[act]] = 1.0
                H_mod = sp.csr_matrix((v_mod, self.s_ix, self.s_ip), shape=(nn, nn))
                if self._has_pardiso and self._s_pardiso is not None:
                    d_new = np.asarray(self._s_pardiso.solve(H_mod, rhs_mod), dtype=np.float64)
                else:
                    d_new = np.asarray(spla.spsolve(H_mod, rhs_mod), dtype=np.float64)
                d_cand = np.clip(d_new, d_lo, 1.0)

            E_cand = _phase_energy(d_cand)
            if E_cand <= E_cur + 1e-14 * (abs(E_cur) + 1.0):
                d = d_cand
                E_cur = E_cand
            else:
                step = d_cand - d
                slope = float(np.dot(grad, step))
                if slope >= 0.0:
                    step = np.clip(-grad / diag_pos, d_lo - d, 1.0 - d)
                    slope = float(np.dot(grad, step))
                t = 1.0
                accepted = False
                for _ in range(40):
                    d_try = np.clip(d + t * step, d_lo, 1.0)
                    E_try = _phase_energy(d_try)
                    if E_try <= E_cur + 1e-4 * t * slope:
                        d = d_try
                        E_cur = E_try
                        accepted = True
                        break
                    t *= 0.5
                if not accepted:
                    break

            grad = H @ d - rhs
            kkt = _box_kkt(d, grad)
            if kkt <= kkt_tol:
                break

        if kkt > kkt_tol:
            for _ in range(300):
                grad = H @ d - rhs
                d_next = np.clip(d - 0.8 * grad / diag_pos, d_lo, 1.0)
                if float(np.max(np.abs(d_next - d))) <= 1e-14:
                    d = d_next
                    break
                d = d_next
            grad = H @ d - rhs
            kkt = _box_kkt(d, grad)

        self.tm["s_solve"] += time.perf_counter() - t0
        return d, kkt


class _CuDSSHandle:


    def __init__(self, indptr: np.ndarray, indices: np.ndarray, n: int, dev: torch.device):
        from nvmath.sparse.advanced import DirectSolver

        self.n = n
        self.dev = dev
        self.K = torch.sparse_csr_tensor(
            torch.tensor(indptr, dtype=torch.int64, device=dev),
            torch.tensor(indices, dtype=torch.int64, device=dev),
            torch.ones(len(indices), dtype=F64, device=dev),
            size=(n, n),
        )
        self.vals = self.K.values()
        self.b = torch.ones(n, dtype=F64, device=dev)
        self.solver = DirectSolver(self.K, self.b)
        self.solver.plan()
        self.solver.factorize()
        self.solver.solve()

    def factor_and_solve(self, rhs: torch.Tensor) -> torch.Tensor:
        self.b.copy_(rhs)
        self.solver.reset_operands(b=self.b)
        self.solver.factorize()
        return self.solver.solve().clone()

    def free(self) -> None:
        try:
            self.solver.free()
        except Exception:
            pass


class CTSGPUSolver:


    def __init__(
        self,
        mesh: P1Mesh,
        mat: VoceAFMaterial = GH4169_MAT,
        pf: PhaseFieldParams = GH4169_PF,
        device: str = "cuda",
    ):
        self.dev = torch.device(device)
        self.mat = mat
        self.pf = pf
        self.name = "gpu_fe"
        self.tm = dict(assemble=0.0, residual=0.0, factor_solve=0.0, s_solve=0.0, plan=0.0)
        self.plan_events: List[Dict[str, Any]] = []
        self._u_handle: Optional[_CuDSSHandle] = None
        self._s_handle: Optional[_CuDSSHandle] = None
        self._build_gpu_mesh(mesh)

    def _sync(self) -> None:
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)

    def _build_gpu_mesh(self, mesh: P1Mesh) -> None:
        self.mesh = mesh
        nn, ne = mesh.n_nodes, mesh.n_elems
        dev = self.dev
        sd = mesh.sd

        self.sd_t = torch.tensor(sd, dtype=torch.long, device=dev)
        self.area_t = torch.tensor(mesh.area, dtype=F64, device=dev)
        self.gx_t = torch.tensor(mesh.gx, dtype=F64, device=dev)
        self.gy_t = torch.tensor(mesh.gy, dtype=F64, device=dev)
        self.free_t = torch.tensor(mesh.free_u, dtype=torch.long, device=dev)
        self.fixed_t = torch.tensor(mesh.fixed_u, dtype=torch.long, device=dev)

        dofs = np.stack(
            [2 * sd[:, 0], 2 * sd[:, 0] + 1, 2 * sd[:, 1], 2 * sd[:, 1] + 1, 2 * sd[:, 2], 2 * sd[:, 2] + 1],
            axis=1,
        )
        self.dofs_t = torch.tensor(dofs, dtype=torch.long, device=dev)

        B = np.zeros((ne, 3, 6), dtype=np.float64)
        for a in range(3):
            B[:, 0, 2 * a] = mesh.gx[:, a]
            B[:, 1, 2 * a + 1] = mesh.gy[:, a]
            B[:, 2, 2 * a] = mesh.gy[:, a]
            B[:, 2, 2 * a + 1] = mesh.gx[:, a]
        self.B_t = torch.tensor(B, dtype=F64, device=dev)
        self.Bt_t = self.B_t.transpose(1, 2).contiguous()

        nf = mesh.free_u.size
        self.nf = nf
        g2f = np.full(2 * nn, -1, dtype=np.int64)
        g2f[mesh.free_u] = np.arange(nf, dtype=np.int64)
        fdofs = g2f[dofs]
        rows = np.repeat(fdofs, 6, axis=1).ravel()
        cols = np.tile(fdofs, (1, 6)).ravel()
        mask = (rows >= 0) & (cols >= 0)
        ip, ix, inv, sel = _csr_pattern(rows, cols, nf, mask)
        u_row_full = np.repeat(np.arange(nf, dtype=np.int64), np.diff(ip))
        u_diag = np.nonzero(u_row_full == ix)[0]
        self.u_inv_t = torch.tensor(inv, dtype=torch.long, device=dev)
        self.u_sel_t = torch.tensor(sel, dtype=torch.long, device=dev)
        self.u_diag_t = torch.tensor(u_diag, dtype=torch.long, device=dev)

        Me_unit = np.array([[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]], dtype=np.float64) / 12.0
        self.Me_t = self.area_t[:, None, None] * torch.tensor(Me_unit, dtype=F64, device=dev)[None, :, :]
        self.Ke_t = self.area_t[:, None, None] * (
            self.gx_t[:, :, None] * self.gx_t[:, None, :] + self.gy_t[:, :, None] * self.gy_t[:, None, :]
        )
        sr = np.repeat(sd, 3, axis=1).ravel()
        sc = np.tile(sd, (1, 3)).ravel()
        sip, six, sinv, _ = _csr_pattern(sr, sc, nn)
        s_row_full = np.repeat(np.arange(nn, dtype=np.int64), np.diff(sip))
        s_diag = np.nonzero(s_row_full == six)[0]
        self.s_inv_t = torch.tensor(sinv, dtype=torch.long, device=dev)
        self.s_row_t = torch.tensor(s_row_full, dtype=torch.long, device=dev)
        self.s_col_t = torch.tensor(six, dtype=torch.long, device=dev)
        self.s_diag_t = torch.tensor(s_diag, dtype=torch.long, device=dev)
        self.s_ip_t = torch.tensor(sip, dtype=torch.int64, device=dev)
        self.s_ix_t = torch.tensor(six, dtype=torch.int64, device=dev)

        if self._u_handle is not None:
            self._u_handle.free()
        if self._s_handle is not None:
            self._s_handle.free()

        self._sync()
        t0 = time.perf_counter()
        self._u_handle = _CuDSSHandle(ip, ix, nf, dev)
        self._s_handle = _CuDSSHandle(sip, six, nn, dev)
        self._sync()
        dt_plan = time.perf_counter() - t0
        self.tm["plan"] += dt_plan
        self.plan_events.append({"n_nodes": nn, "n_elems": ne, "plan_s": dt_plan})

    def reset_mesh(self, mesh: P1Mesh) -> None:
        self._build_gpu_mesh(mesh)

    def _strain_gpu(self, u: torch.Tensor) -> torch.Tensor:
        sd = self.sd_t
        ux = u[2 * sd]
        uy = u[2 * sd + 1]
        e11 = (self.gx_t * ux).sum(dim=1)
        e22 = (self.gy_t * uy).sum(dim=1)
        e12 = 0.5 * ((self.gy_t * ux).sum(dim=1) + (self.gx_t * uy).sum(dim=1))
        return torch.stack([e11, e22, e12], dim=1)

    def _assemble_fint_and_K_gpu(
        self,
        u: torch.Tensor,
        ge: torch.Tensor,
        ep0: torch.Tensor,
        p0: torch.Tensor,
        a0: torch.Tensor,
        need_K: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        self._sync()
        t0 = time.perf_counter()
        eps = self._strain_gpu(u)
        res = constitutive_voce_af_amor_torch(eps, ep0, p0, a0, ge, self.mat, need_tangent=need_K)
        fe = self.area_t[:, None] * torch.bmm(self.Bt_t, res["stress"].unsqueeze(-1)).squeeze(-1)
        f_int = torch.zeros(2 * self.mesh.n_nodes, dtype=F64, device=self.dev)
        f_int.index_add_(0, self.dofs_t.reshape(-1), fe.reshape(-1))
        if not need_K:
            self._sync()
            self.tm["residual"] += time.perf_counter() - t0
            return f_int, res

        Ke = self.area_t[:, None, None] * torch.bmm(self.Bt_t, torch.bmm(res["D"], self.B_t))
        vals = self._u_handle.vals
        vals.zero_()
        vals.index_add_(0, self.u_inv_t, Ke.reshape(-1)[self.u_sel_t])
        self._sync()
        self.tm["assemble"] += time.perf_counter() - t0
        return f_int, res

    def solve_mechanics(
        self,
        st: CTSState,
        d_cur: np.ndarray,
        f_ext: np.ndarray,
        tol: float = 1e-8,
        max_iter: int = 25,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray], float, bool]:
        dev = self.dev
        d_t = torch.tensor(d_cur, dtype=F64, device=dev)
        q = 1.0 - d_t[self.sd_t]
        ge = self.pf.kappa + p1_moment2_torch(q[:, 0], q[:, 1], q[:, 2])

        u = torch.tensor(st.u, dtype=F64, device=dev)
        u[self.fixed_t] = 0.0
        f_ext_t = torch.tensor(f_ext, dtype=F64, device=dev)
        ep0 = torch.tensor(st.ep, dtype=F64, device=dev)
        p0 = torch.tensor(st.p, dtype=F64, device=dev)
        a0 = torch.tensor(st.a, dtype=F64, device=dev)

        free = self.free_t
        f_scale = max(float(torch.linalg.norm(f_ext_t[free]).item()), 1.0)

        f_int, res = self._assemble_fint_and_K_gpu(u, ge, ep0, p0, a0, need_K=True)
        r = f_ext_t[free] - f_int[free]
        rel = float(torch.linalg.norm(r).item()) / f_scale

        def _to_np(res_t: Dict[str, torch.Tensor]) -> Dict[str, np.ndarray]:
            return {
                k: res_t[k].detach().cpu().numpy()
                for k in ("stress", "psi_plus", "psi_I", "psi_II", "psi_minus", "ep", "p", "a", "dp", "Dref")
            }

        if rel <= tol:
            return u.detach().cpu().numpy(), _to_np(res), rel, True

        for _it in range(max_iter):
            self._sync()
            t0 = time.perf_counter()
            du = self._u_handle.factor_and_solve(r)
            self._sync()
            self.tm["factor_solve"] += time.perf_counter() - t0

            def _try_dir_gpu(step_vec: torch.Tensor, trials: int = 16) -> bool:
                nonlocal u, f_int, res, rel
                if not bool(torch.isfinite(step_vec).all().item()):
                    return False
                alpha = 1.0
                b_rel, b_u, b_res, b_fint = rel, u, res, f_int
                for _ls in range(trials):
                    u_try = u.clone()
                    u_try[free] += alpha * step_vec
                    f_try, res_try = self._assemble_fint_and_K_gpu(u_try, ge, ep0, p0, a0, need_K=False)
                    r_try = f_ext_t[free] - f_try[free]
                    rel_try = float(torch.linalg.norm(r_try).item()) / f_scale
                    if rel_try < b_rel:
                        b_rel, b_u, b_res, b_fint = rel_try, u_try, res_try, f_try
                    if rel_try <= (1.0 - 1e-4 * alpha) * rel or rel_try <= tol:
                        u, f_int, res, rel = u_try, f_try, res_try, rel_try
                        return True
                    alpha *= 0.5
                if b_rel < 0.9999 * rel:
                    u, f_int, res, rel = b_u, b_fint, b_res, b_rel
                    return True
                return False

            accepted = _try_dir_gpu(du, trials=16)

            if not accepted:
                vals = self._u_handle.vals
                base_diag = vals[self.u_diag_t].clone()
                scale = max(float(base_diag.abs().max().item()) if base_diag.numel() else 1.0, 1.0)
                for damping in (1e-8, 1e-6, 1e-4, 1e-3, 1e-2):
                    vals[self.u_diag_t] = base_diag + (damping * scale)
                    self._sync()
                    t0 = time.perf_counter()
                    du_d = self._u_handle.factor_and_solve(r)
                    self._sync()
                    self.tm["factor_solve"] += time.perf_counter() - t0
                    if _try_dir_gpu(du_d, trials=20):
                        accepted = True
                        break
                vals[self.u_diag_t] = base_diag

            if not accepted:
                return u.detach().cpu().numpy(), _to_np(res), rel, False

            if rel <= tol:
                return u.detach().cpu().numpy(), _to_np(res), rel, True

            _, res = self._assemble_fint_and_K_gpu(u, ge, ep0, p0, a0, need_K=True)
            r = f_ext_t[free] - f_int[free]

        return u.detach().cpu().numpy(), _to_np(res), rel, (rel <= tol)

    def solve_phase(
        self,
        drive: np.ndarray,
        fdeg: np.ndarray,
        d_lo: np.ndarray,
        d_init: np.ndarray,
        kkt_tol: float = 1e-12,
        max_pdas: int = 35,
    ) -> Tuple[np.ndarray, float]:

        self._sync()
        t0 = time.perf_counter()
        dev = self.dev
        nn = self.mesh.n_nodes
        drive_t = torch.tensor(drive, dtype=F64, device=dev)
        fdeg_t = torch.tensor(fdeg, dtype=F64, device=dev)
        dlo_t = torch.tensor(d_lo, dtype=F64, device=dev)
        d = torch.tensor(np.clip(np.maximum(d_init, d_lo), 0.0, 1.0), dtype=F64, device=dev)

        ac = (self.pf.Gc / self.pf.ell) * fdeg_t
        bc = (self.pf.Gc * self.pf.ell) * fdeg_t
        He = (2.0 * drive_t + ac)[:, None, None] * self.Me_t + bc[:, None, None] * self.Ke_t

        h_base = torch.zeros(self.s_col_t.shape[0], dtype=F64, device=dev)
        h_base.index_add_(0, self.s_inv_t, He.reshape(-1))
        H_csr = torch.sparse_csr_tensor(self.s_ip_t, self.s_ix_t, h_base, size=(nn, nn))

        rhs = torch.zeros(nn, dtype=F64, device=dev)
        be = (2.0 * drive_t * self.area_t / 3.0)[:, None].expand(-1, 3)
        rhs.index_add_(0, self.sd_t.reshape(-1), be.reshape(-1))

        diag_pos = h_base[self.s_diag_t].clamp_min(1e-30)
        ones = torch.ones_like(dlo_t)

        def _box_kkt_t(dv: torch.Tensor, gv: torch.Tensor) -> float:
            pg = torch.clamp(-gv / diag_pos, min=dlo_t - dv, max=ones - dv)
            return float(pg.abs().max().item())

        def _phase_energy_t(dv: torch.Tensor) -> float:
            return 0.5 * float(torch.dot(dv, torch.mv(H_csr, dv)).item()) - float(torch.dot(rhs, dv).item())

        grad = torch.mv(H_csr, d) - rhs
        kkt = _box_kkt_t(d, grad)
        if kkt <= kkt_tol:
            self._sync()
            self.tm["s_solve"] += time.perf_counter() - t0
            return d.detach().cpu().numpy(), kkt

        E_cur = _phase_energy_t(d)
        vals = self._s_handle.vals
        zeros = torch.zeros_like(dlo_t)
        zeros_nz = torch.zeros_like(h_base)
        for _ in range(max(max_pdas, 40)):
            z = d - grad / diag_pos
            act_lo = z <= dlo_t
            act_hi = z >= 1.0
            act = act_lo | act_hi
            d_bc = torch.where(act_lo, dlo_t, torch.where(act_hi, ones, zeros))
            if bool(act.all().item()):
                d_cand = d_bc
            else:
                rhs_mod = rhs - torch.mv(H_csr, d_bc)
                rhs_mod = torch.where(act, d_bc, rhs_mod)
                mask_zero = act[self.s_row_t] | act[self.s_col_t]
                vals.copy_(torch.where(mask_zero, zeros_nz, h_base))
                vals[self.s_diag_t[act]] = 1.0
                d_new = self._s_handle.factor_and_solve(rhs_mod)
                d_cand = torch.clamp(torch.maximum(d_new, dlo_t), 0.0, 1.0)

            E_cand = _phase_energy_t(d_cand)
            if E_cand <= E_cur + 1e-14 * (abs(E_cur) + 1.0):
                d = d_cand
                E_cur = E_cand
            else:
                step = d_cand - d
                slope = float(torch.dot(grad, step).item())
                if slope >= 0.0:
                    step = torch.clamp(-grad / diag_pos, min=dlo_t - d, max=ones - d)
                    slope = float(torch.dot(grad, step).item())
                t = 1.0
                accepted = False
                for _ in range(40):
                    d_try = torch.clamp(torch.maximum(d + t * step, dlo_t), 0.0, 1.0)
                    E_try = _phase_energy_t(d_try)
                    if E_try <= E_cur + 1e-4 * t * slope:
                        d = d_try
                        E_cur = E_try
                        accepted = True
                        break
                    t *= 0.5
                if not accepted:
                    break

            grad = torch.mv(H_csr, d) - rhs
            kkt = _box_kkt_t(d, grad)
            if kkt <= kkt_tol:
                break

        if kkt > kkt_tol:
            for _ in range(300):
                grad = torch.mv(H_csr, d) - rhs
                d_next = torch.clamp(torch.maximum(d - 0.8 * grad / diag_pos, dlo_t), 0.0, 1.0)
                if float((d_next - d).abs().max().item()) <= 1e-14:
                    d = d_next
                    break
                d = d_next
            grad = torch.mv(H_csr, d) - rhs
            kkt = _box_kkt_t(d, grad)

        self._sync()
        self.tm["s_solve"] += time.perf_counter() - t0
        return d.detach().cpu().numpy(), kkt


@dataclass
class StepReport:
    converged: bool
    stagger_iters: int
    capped: bool
    force_rel: float
    kkt: float


def coupled_step_fe(
    solver: CTSCPUSolver | CTSGPUSolver,
    st: CTSState,
    f_ext: np.ndarray,
    accumulate: bool = True,
    force_tol: float = 1e-5,
    kkt_tol: float = 1e-12,
    max_stagger: int = 300,
) -> StepReport:

    mesh = solver.mesh
    pf = solver.pf
    d_lo = st.d_old.copy()
    d_cur = np.maximum(st.d.copy(), d_lo)
    wd = _element_wd_np(mesh, d_lo)
    d_prev = d_cur.copy()
    prev_r = np.zeros_like(d_cur)
    last_d_diff = 1.0

    last_force = float("inf")
    last_kkt = float("inf")
    last_res = None
    u_sol = st.u.copy()
    u_warm = st.u.copy()

    for it in range(1, max_stagger + 1):
        ew_tol = force_tol if it == 1 else min(max(0.1 * last_d_diff, force_tol), 5e-4)
        st_tmp_u = st.u
        st.u = u_warm
        u_sol, res, f_rel, ok_u = solver.solve_mechanics(st, d_cur, f_ext, tol=ew_tol, max_iter=35)
        st.u = st_tmp_u
        last_force = f_rel
        last_res = res
        if not ok_u and f_rel > max(5e-3, 10.0 * ew_tol):
            return StepReport(False, it, False, f_rel, last_kkt)
        u_warm = u_sol

        psi_p, dref_eff = dual_gc_drive_and_dref_np(res, pf.gc_ratio)
        if accumulate:
            dae = wd * np.maximum(np.maximum(psi_p, 0.0) - np.maximum(st.psi_prev, 0.0), 0.0)
            dap = wd * (1.0 - pf.chi) * np.maximum(dref_eff, 0.0)
            ae_tr = st.ae + dae
            ap_tr = st.ap + dap
        else:
            ae_tr = st.ae
            ap_tr = st.ap
        fdeg = fatigue_f_np(ae_tr + ap_tr, pf.alphaT)
        drive = psi_p

        d_raw, kkt = solver.solve_phase(drive, fdeg, d_lo, d_cur, kkt_tol=kkt_tol)
        last_kkt = kkt
        diff = d_raw - d_cur
        d_inf = float(np.max(np.abs(diff)))
        last_d_diff = d_inf

        if d_inf <= 1e-5 and kkt <= max(kkt_tol, 1e-10):
            d_cur = d_raw
            if f_rel > force_tol or d_inf > 1e-7:
                st_tmp_u = st.u
                st.u = u_warm
                u_sol, res, f_rel, ok_u = solver.solve_mechanics(
                    st, d_cur, f_ext, tol=force_tol, max_iter=35
                )
                st.u = st_tmp_u
                last_force = f_rel
                last_res = res
                u_warm = u_sol
            if f_rel <= force_tol:
                st.u[:] = u_sol
                st.d[:] = d_cur
                st.d_old[:] = d_cur
                st.ep[:] = last_res["ep"]
                st.p[:] = last_res["p"]
                st.a[:] = last_res["a"]
                psi_f, dref_f = dual_gc_drive_and_dref_np(last_res, pf.gc_ratio)
                if accumulate:
                    st.ae[:] = st.ae + wd * np.maximum(
                        np.maximum(psi_f, 0.0) - np.maximum(st.psi_prev, 0.0), 0.0
                    )
                    st.ap[:] = st.ap + wd * (1.0 - pf.chi) * np.maximum(dref_f, 0.0)
                    st.psi_prev[:] = np.maximum(psi_f, 0.0)
                    st.H[:] = np.maximum(st.H, psi_f)
                else:
                    st.psi_prev[:] = np.maximum(psi_f, 0.0)
                    st.H[:] = np.maximum(st.H, psi_f)
                return StepReport(True, it, False, last_force, last_kkt)

        free_mask = ((d_raw > d_lo + 1e-12) & (d_raw < 1.0 - 1e-12)) | (
            (d_cur > d_lo + 1e-12) & (d_cur < 1.0 - 1e-12)
        )
        if it > 1 and np.any(free_mask):
            dd = d_cur[free_mask] - d_prev[free_mask]
            dr = diff[free_mask] - prev_r[free_mask]
            den_f = float(np.dot(dd, dd))
            if den_f > 1e-24:
                num_f = float(np.dot(dd, dr))
                theta_f = min(max(-1.0 - num_f / den_f, 0.0), 9.0)
            else:
                theta_f = 0.0
        else:
            theta_f = 0.0
        omega = 1.0 / (1.0 + theta_f)
        d_prev = d_cur.copy()
        prev_r = diff.copy()
        d_cur = np.clip(np.maximum(d_cur + omega * diff, d_lo), 0.0, 1.0)

    return StepReport(False, max_stagger, True, last_force, last_kkt)


def load_step_bisect(
    solver: CTSCPUSolver | CTSGPUSolver,
    st: CTSState,
    f_prev: np.ndarray,
    f_target: np.ndarray,
    accumulate: bool = True,
    force_tol: float = 1e-5,
    max_stagger: int = 300,
    depth: int = 0,
    max_depth: int = 10,
) -> StepReport:

    snap = st.copy()
    stag_eff = max(max_stagger, 600) if depth >= 3 else max_stagger
    rep = coupled_step_fe(
        solver, st, f_target, accumulate=accumulate, force_tol=force_tol, max_stagger=stag_eff
    )
    if rep.converged:
        return rep
    if depth >= max_depth:
        st.restore(snap)
        return rep
    st.restore(snap)
    f_mid = 0.5 * (f_prev + f_target)
    r1 = load_step_bisect(
        solver, st, f_prev, f_mid, accumulate=accumulate,
        force_tol=force_tol, max_stagger=max_stagger, depth=depth + 1, max_depth=max_depth,
    )
    if not r1.converged:
        st.restore(snap)
        return r1
    r2 = load_step_bisect(
        solver, st, f_mid, f_target, accumulate=accumulate,
        force_tol=force_tol, max_stagger=max_stagger, depth=depth + 1, max_depth=max_depth,
    )
    if not r2.converged:
        st.restore(snap)
        return r2
    return StepReport(
        True,
        r1.stagger_iters + r2.stagger_iters,
        r1.capped or r2.capped,
        max(r1.force_rel, r2.force_rel),
        max(r1.kkt, r2.kkt),
    )


def run_one_cycle_fe(
    solver: CTSCPUSolver | CTSGPUSolver,
    st: CTSState,
    f_peak: np.ndarray,
    R_ratio: float = 0.05,
    force_tol: float = 1e-5,
    max_stagger: int = 300,
) -> StepReport:

    seq = (0.75, 0.50, 0.25, R_ratio, 0.25, 0.50, 0.75, 1.0)
    f_prev = f_peak.copy()
    tot_it = 0
    capped = False
    max_f = 0.0
    max_k = 0.0
    for lam in seq:
        f_cur = lam * f_peak
        rep = load_step_bisect(
            solver, st, f_prev, f_cur, accumulate=True, force_tol=force_tol, max_stagger=max_stagger
        )
        tot_it += rep.stagger_iters
        capped = capped or rep.capped
        max_f = max(max_f, rep.force_rel)
        max_k = max(max_k, rep.kkt)
        if not rep.converged:
            return StepReport(False, tot_it, capped, max_f, max_k)
        f_prev = f_cur
    return StepReport(True, tot_it, capped, max_f, max_k)


def save_fields_npz(mesh: P1Mesh, st: CTSState, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    X = np.column_stack([mesh.x, mesh.y])
    np.savez_compressed(
        path,
        X=X,
        T=mesh.sd,
        u=st.u.reshape(-1, 2),
        d=st.d,
        p=st.p,
        abar=st.ae + st.ap,
        ae=st.ae,
        ap=st.ap,
    )


def _amr_refine_if_needed(
    gr: NVBGrid,
    mesh: P1Mesh,
    st: CTSState,
    beta_deg: float,
    Pmax: float,
    solver: CTSCPUSolver | CTSGPUSolver,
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
        solver.reset_mesh(cur_mesh)
    if f_ext is None:
        _, f_ext, _ = compile_6hole_cts(gr, beta_deg, P_max_per_B=Pmax)
    return cur_mesh, f_ext, cur_st, refined


def run_cts_fe(
    beta_deg: float = 45.0,
    backend: str = "cpu_fe",
    mode: str = "fixed",
    mesh_path: Optional[str | Path] = None,
    out_dir: str | Path = "runs/cts_xie2023/tmp",
    da_pre_target: float = 0.30,
    da_mix_target: float = 4.30,
    Pmax: float = 1000.0,
    R_ratio: float = 0.05,
    alphaT: float = 2900.0,
    gc_ratio: float = 1.0,
    jump_cap: int = 2500,
    force_tol: float = 1e-5,
    max_stagger: int = 300,
    fixed_9k8: bool = True,
    cpu_ref_summary: Optional[str | Path] = None,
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
    mesh, f_mode1, bal0 = compile_6hole_cts(gr, 0.0, P_max_per_B=Pmax)
    if backend == "gpu_fe":
        solver: CTSCPUSolver | CTSGPUSolver = CTSGPUSolver(mesh, GH4169_MAT, pf, device="cuda")
    else:
        solver = CTSCPUSolver(mesh, GH4169_MAT, pf)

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

    def log_row(stage: str, dN: int, sk: CrackSkeleton, rep: StepReport) -> None:
        nonlocal block_id, saved_2mm, saved_5mm
        block_id += 1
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
            print(
                f"[{backend}|{mode}|b={beta_deg:.0f}] blk={block_id:3d} {stage:6s} "
                f"N={N_total:6d} (mix={N_mixed:6d}, dN={dN:4d}) arc={sk.arc:6.3f}mm "
                f"tip=({sk.tip[0]:.2f},{sk.tip[1]:.2f}) ang={ang:6.2f} "
                f"nn={mesh.n_nodes:5d} it={rep.stagger_iters:3d} f={rep.force_rel:.1e} t={wall:.1f}s",
                flush=True,
            )

    f_prev = np.zeros_like(f_mode1)
    for lam in (0.25, 0.50, 0.75, 1.0):
        f_cur = lam * f_mode1
        rep = load_step_bisect(
            solver, st, f_prev, f_cur, accumulate=True, force_tol=force_tol, max_stagger=max_stagger
        )
        if not rep.converged:
            raise RuntimeError(f"Initial ramp failed at lam={lam}")
        f_prev = f_cur
    if mode == "amr":
        mesh, f_mode1, st, _ = _amr_refine_if_needed(gr, mesh, st, 0.0, Pmax, solver)

    sk_pre = extract_cts_skeleton(mesh, st.d, origin_pre)
    m_jump = 60
    for _ in range(2):
        rep = run_one_cycle_fe(solver, st, f_mode1, R_ratio=R_ratio, force_tol=force_tol, max_stagger=max_stagger)
        if not rep.converged:
            raise RuntimeError("Stage 1 initial cycle failed")
        N_total += 1
        N_pre += 1
        if mode == "amr":
            mesh, f_mode1, st, _ = _amr_refine_if_needed(gr, mesh, st, 0.0, Pmax, solver)
        sk_pre = extract_cts_skeleton(mesh, st.d, origin_pre)
        log_row("stage1", 1, sk_pre, rep)
        if sk_pre.arc >= da_pre_target:
            break

    while sk_pre.arc < da_pre_target:
        ae0, ap0, p0_c = st.ae.copy(), st.ap.copy(), st.p.copy()
        rep1 = run_one_cycle_fe(solver, st, f_mode1, R_ratio=R_ratio, force_tol=force_tol, max_stagger=max_stagger)
        if not rep1.converged:
            raise RuntimeError("Stage 1 rate cycle failed")
        N_total += 1
        N_pre += 1
        sk_pre = extract_cts_skeleton(mesh, st.d, origin_pre)
        if sk_pre.arc >= da_pre_target:
            log_row("stage1", 1, sk_pre, rep1)
            break

        dae_c = np.maximum(st.ae - ae0, 0.0)
        dap_c = np.maximum(st.ap - ap0, 0.0)
        dp_c = np.maximum(st.p - p0_c, 0.0)
        snap = st.copy()
        arc_before = sk_pre.arc
        m_try = min(m_jump, jump_cap)
        jumped = False
        while m_try >= 1:
            st.restore(snap)
            n_sub = 4 if m_try >= 40 else (2 if m_try >= 10 else 1)
            djn = m_try / n_sub
            ok_j = True
            tot_j_it = 0
            max_j_f = 0.0
            max_j_k = 0.0
            for _ in range(n_sub):
                st.ae[:] = st.ae + djn * dae_c
                st.ap[:] = st.ap + djn * dap_c
                st.p[:] = st.p + djn * dp_c
                rj = coupled_step_fe(
                    solver, st, f_mode1, accumulate=False, force_tol=force_tol, max_stagger=max_stagger
                )
                tot_j_it += rj.stagger_iters
                max_j_f = max(max_j_f, rj.force_rel)
                max_j_k = max(max_j_k, rj.kkt)
                if not rj.converged:
                    ok_j = False
                    break
            repj = StepReport(ok_j, tot_j_it, not ok_j, max_j_f, max_j_k)
            if repj.converged:
                sk_try = extract_cts_skeleton(mesh, st.d, origin_pre)
                da_step = sk_try.arc - arc_before
                da_pre_lim = min(0.18, max(0.03, 0.7 * da_pre_target))
                if da_step <= da_pre_lim or m_try <= 5:
                    N_total += m_try
                    N_pre += m_try
                    sk_pre = sk_try
                    jumped = True
                    if mode == "amr":
                        mesh, f_mode1, st, _ = _amr_refine_if_needed(gr, mesh, st, 0.0, Pmax, solver)
                        sk_pre = extract_cts_skeleton(mesh, st.d, origin_pre)
                    log_row("stage1", m_try, sk_pre, repj)
                    if da_step < 0.04:
                        m_jump = min(int(m_try * 2), jump_cap)
                    elif da_step > 0.12:
                        m_jump = max(int(m_try * 0.6), 10)
                    else:
                        m_jump = m_try
                    break
            m_try //= 2
        if not jumped:
            st.restore(snap)
            m_jump = max(m_jump // 2, 10)
            log_row("stage1", 1, sk_pre, rep1)

    _, f_mixed, _ = compile_6hole_cts(gr, beta_deg, P_max_per_B=Pmax)
    f_prev = f_mode1.copy()
    tot_s2_it = 0
    max_s2_f = 0.0
    for k in range(1, 11):
        frac = k / 10.0
        f_cur = (1.0 - frac) * f_mode1 + frac * f_mixed
        rep = load_step_bisect(
            solver, st, f_prev, f_cur, accumulate=False, force_tol=force_tol, max_stagger=max_stagger
        )
        if not rep.converged:
            raise RuntimeError(f"Stage 2 reorientation failed at step {k}/10")
        tot_s2_it += rep.stagger_iters
        max_s2_f = max(max_s2_f, rep.force_rel)
        f_prev = f_cur
    if mode == "amr":
        mesh, f_mixed, st, _ = _amr_refine_if_needed(gr, mesh, st, beta_deg, Pmax, solver)

    sk_switch = extract_cts_skeleton(mesh, st.d, origin_pre)
    origin_mix = sk_switch.tip
    sk_mix = extract_cts_skeleton(mesh, st.d, origin_mix)
    log_row("stage2", 0, sk_mix, StepReport(True, tot_s2_it, False, max_s2_f, 0.0))

    m_jump = 120
    for _ in range(2):
        rep = run_one_cycle_fe(solver, st, f_mixed, R_ratio=R_ratio, force_tol=force_tol, max_stagger=max_stagger)
        if not rep.converged:
            raise RuntimeError("Stage 3 baseline cycle failed")
        N_total += 1
        N_mixed += 1
        if mode == "amr":
            mesh, f_mixed, st, _ = _amr_refine_if_needed(gr, mesh, st, beta_deg, Pmax, solver)
        sk_mix = extract_cts_skeleton(mesh, st.d, origin_mix)
        log_row("stage3", 1, sk_mix, rep)
        if sk_mix.arc >= da_mix_target:
            break

    while sk_mix.arc < da_mix_target:
        ae0, ap0 = st.ae.copy(), st.ap.copy()
        rep1 = run_one_cycle_fe(solver, st, f_mixed, R_ratio=R_ratio, force_tol=force_tol, max_stagger=max_stagger)
        if not rep1.converged:
            raise RuntimeError("Stage 3 rate cycle failed")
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
            n_sub = 4 if m_try >= 40 else (2 if m_try >= 10 else 1)
            djn = m_try / n_sub
            ok_j = True
            tot_j_it = 0
            max_j_f = 0.0
            max_j_k = 0.0
            for _ in range(n_sub):
                st.ae[:] = st.ae + djn * dae_c
                st.ap[:] = st.ap + djn * dap_c
                rj = coupled_step_fe(
                    solver, st, f_mixed, accumulate=False, force_tol=force_tol, max_stagger=max_stagger
                )
                tot_j_it += rj.stagger_iters
                max_j_f = max(max_j_f, rj.force_rel)
                max_j_k = max(max_j_k, rj.kkt)
                if not rj.converged:
                    ok_j = False
                    break
            repj = StepReport(ok_j, tot_j_it, not ok_j, max_j_f, max_j_k)
            if repj.converged:
                sk_try = extract_cts_skeleton(mesh, st.d, origin_mix)
                da_step = sk_try.arc - arc_before
                if da_step <= da_lim or m_try <= 5:
                    N_total += m_try
                    N_mixed += m_try
                    sk_mix = sk_try
                    jumped = True
                    if mode == "amr":
                        mesh, f_mixed, st, _ = _amr_refine_if_needed(gr, mesh, st, beta_deg, Pmax, solver)
                        sk_mix = extract_cts_skeleton(mesh, st.d, origin_mix)
                    log_row("stage3", m_try, sk_mix, repj)
                    if da_step < 0.08:
                        m_jump = min(int(m_try * 2), jump_cap)
                    elif da_step > 0.22:
                        m_jump = max(int(m_try * 0.65), 10)
                    else:
                        m_jump = m_try
                    break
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

    summary: Dict[str, Any] = {
        "backend": backend,
        "mode": mode,
        "beta_deg": beta_deg,
        "alphaT": alphaT,
        "gc_ratio": gc_ratio,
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

    (out_path / "summary.json").write_text(
        json.dumps(json_sanitize(summary), indent=2), encoding="utf-8"
    )

    if backend == "gpu_fe":
        pt = {
            "assemble": solver.tm["assemble"],
            "residual": solver.tm["residual"],
            "factor_solve": solver.tm["factor_solve"],
            "s_solve": solver.tm["s_solve"],
            "plan": solver.tm["plan"],
            "total_wall_s": wall_total,
            "plan_events": getattr(solver, "plan_events", []),
        }
        (out_path / "phase_time.json").write_text(json.dumps(pt, indent=2), encoding="utf-8")

    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="GH4169 CTS CPU-FE / GPU-FE Runner")
    ap.add_argument("--backend", choices=["cpu_fe", "gpu_fe"], default="cpu_fe")
    ap.add_argument("--mode", choices=["fixed", "amr"], default="fixed")
    ap.add_argument("--beta", type=float, default=45.0)
    ap.add_argument("--mesh", type=str, default=None)
    ap.add_argument("--fixed-35k", action="store_true", help="Use full 34,900-node fixed_fine_cts_a218.msh")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--da-pre", type=float, default=0.30)
    ap.add_argument("--da-mix", type=float, default=4.30)
    ap.add_argument("--alphaT", type=float, default=2900.0)
    ap.add_argument("--gc-ratio", type=float, default=1.0, help="Mode-II/Mode-I toughness ratio G_{c,II}/G_{c,I} in (0, 1]")
    ap.add_argument("--jump-cap", type=int, default=2500)
    ap.add_argument("--force-tol", type=float, default=1e-5)
    ap.add_argument("--cpu-ref", type=str, default=None)
    args = ap.parse_args()

    res = run_cts_fe(
        beta_deg=args.beta,
        backend=args.backend,
        mode=args.mode,
        mesh_path=args.mesh,
        out_dir=args.out,
        da_pre_target=args.da_pre,
        da_mix_target=args.da_mix,
        alphaT=args.alphaT,
        gc_ratio=args.gc_ratio,
        jump_cap=args.jump_cap,
        force_tol=args.force_tol,
        fixed_9k8=not args.fixed_35k,
        cpu_ref_summary=args.cpu_ref,
        verbose=True,
    )
    print("DONE:", json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()

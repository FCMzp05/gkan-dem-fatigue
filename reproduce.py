from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable

EL_CTAM = [
    "--solver", "dem", "--device", "cuda", "--schedule", "peak", "--amr",
    "--stagger-tol", "1e-4", "--stagger-persist", "3", "--stagger-persist-tol", "1e-3",
    "--stagger-guard", "0.12", "--max-stagger", "80",
    "--iter-init", "1500", "--iter-u-max", "125", "--iter-d-max", "19",
    "--u-res-tol", "0.1", "--u-e-tol", "1e-6", "--u-e-forcing", "0.01",
    "--d-res-tol", "1e-3", "--d-e-tol", "1e-6", "--d-e-forcing", "0.1", "--d-e-power", "2.0",
    "--check-every", "10", "--keep-history", "true", "--compile", "loss", "--net-dtype", "float32",
    "--save-every", "0", "--checkpoint-every", "0", "--print-every", "20",
]

EP_CTAM_BASE = [
    "--solver", "gkan", "--cert", "inc", "--inc", "hist", "--transfer", "--pfeat", "--snet",
    "--nu", "20", "--nu-init", "1500", "--n-init", "2", "--nd", "19", "--nd-init", "1500",
    "--d-cert", "proj", "--tau-g", "0.12", "--q", "1", "--kmax", "40",
    "--cold-early-stop", "--skip-s-unchanged", "--ckpt-every", "100",
]


def _cts_cj(mode: str, beta: float, u_dtype: str, da_mix: float, out: str) -> list[str]:
    return [
        PY, "-u", "-m", "epf.cts_dem",
        "--mode", mode,
        "--beta", f"{beta:.1f}",
        "--u-dtype", u_dtype,
        "--s-dtype", "float32",
        "--nu", "300",
        "--nu-init", "2000" if u_dtype == "float32" else "3000",
        "--nu-inner", "16",
        "--nu-unload", "100",
        "--nd", "12",
        "--nd-init", "800",
        "--tol-u", "0.15",
        "--tol-s", "1e-4",
        "--tau-p", "1e-3",
        "--q-persist", "1",
        "--tau-g", "0.45",
        "--tau-g-s", "0.12",
        "--tau-plat", "0.02",
        "--q-u", "2",
        "--kmax", "40",
        "--da-pre", "0.30",
        "--da-mix", f"{da_mix:.2f}",
        "--alphaT", "3200.0",
        "--gc-ratio", "0.70",
        "--out", out,
    ]


def build_cases(out_root: str) -> dict[str, list[str]]:
    return {
        "el_sent": [
            PY, "-u", "cases/sent_carrara.py", "--base-mesh", "half_amr_base",
            "--load-ratio", "-1", "--split", "spectral", "--alpha-kind", "psi_plus",
            "--cycles", "600", "--stop-da", "0.49", "--out", f"{out_root}/el_sent", *EL_CTAM,
        ],
        "el_sens_r0": [
            PY, "-u", "cases/sens_carrara.py", "--load-ratio", "0",
            "--cycles", "2500", "--stop-da", "0.6", "--out", f"{out_root}/el_sens_r0", *EL_CTAM,
        ],
        "el_sens_rm1": [
            PY, "-u", "cases/sens_carrara.py", "--load-ratio", "-1",
            "--cycles", "2500", "--stop-da", "0.6", "--out", f"{out_root}/el_sens_rm1", *EL_CTAM,
        ],
        "el_ct": [
            PY, "-u", "cases/carrara_sym.py", "cct_half", "--load-ratio", "0",
            "--cycles", "1500", "--stop-da", "27.3", "--out", f"{out_root}/el_ct", *EL_CTAM,
        ],
        "el_tpb": [
            PY, "-u", "cases/carrara_sym.py", "tpb_half", "--load-ratio", "0",
            "--cycles", "1500", "--stop-da", "17.6", "--out", f"{out_root}/el_tpb", *EL_CTAM,
        ],
        "ep_dent_fp64": [
            PY, "-u", "-m", "epf.ctam_epf", "--kind", "dent", "--umax", "1e-3",
            "--mesh", "data/meshes_epf/dent_h010.msh", "--cycles", "800", "--stop-da", "0.151",
            "--net-dtype", "float64", "--out", f"{out_root}/ep_dent_fp64", *EP_CTAM_BASE,
        ],
        "ep_dent_fp32": [
            PY, "-u", "-m", "epf.ctam_epf", "--kind", "dent", "--umax", "1e-3",
            "--mesh", "data/meshes_epf/dent_h010.msh", "--cycles", "800", "--stop-da", "0.151",
            "--net-dtype", "float32", "--out", f"{out_root}/ep_dent_fp32", *EP_CTAM_BASE,
        ],
        "ep_sent_fp64": [
            PY, "-u", "-m", "epf.ctam_epf", "--kind", "sent", "--umax", "1e-3",
            "--mesh", "data/meshes_epf/sent_h010.msh", "--cycles", "800", "--stop-da", "0.41",
            "--net-dtype", "float64", "--out", f"{out_root}/ep_sent_fp64", *EP_CTAM_BASE,
        ],
        "ep_tpb_fp64": [
            PY, "-u", "-m", "epf.ctam_epf", "--kind", "tpb", "--umax", "5e-3",
            "--mesh", "data/meshes_epf/tpb_h015.msh", "--cycles", "460", "--stop-da", "0.251",
            "--net-dtype", "float64", "--out", f"{out_root}/ep_tpb_fp64", *EP_CTAM_BASE,
        ],
        "ep_fine_sent_u64d32": [
            PY, "-u", "-m", "epf.ctam_epf", "--kind", "sent", "--umax", "1e-3",
            "--mesh", "data/meshes_epf/sent_h005.msh", "--cycles", "800", "--stop-da", "0.41",
            "--net-dtype", "float64", "--s-dtype", "float32",
            "--out", f"{out_root}/ep_fine_sent_u64d32", *EP_CTAM_BASE,
        ],
        "ep_dent_fe": [
            PY, "-u", "-m", "epf.ctam_epf", "--solver", "fe", "--cset",
            "--kind", "dent", "--umax", "1e-3", "--mesh", "data/meshes_epf/dent_h010.msh",
            "--cycles", "800", "--stop-da", "0.151", "--out", f"{out_root}/ep_dent_fe",
        ],
        "ct_gh4169_gkan": [
            PY, "-u", "-m", "epf.ct_dem", "--solver", "gkan", "--phase", "snet",
            "--net-dtype", "float32", "--s-dtype", "float32", "--tol-u", "0.15",
            "--history", "40", "--newton", "4", "--s-max-iter", "40", "--nd-init", "1500",
            "--tol-s", "1e-4", "--out", f"{out_root}/ct_gh4169_gkan",
        ],
        "ct_gh4169_mlp": [
            PY, "-u", "-m", "epf.ct_dem", "--solver", "gkan", "--no-kan", "--neurons", "64",
            "--phase", "snet", "--net-dtype", "float32", "--s-dtype", "float32", "--tol-u", "0.15",
            "--history", "40", "--newton", "4", "--s-max-iter", "40", "--nd-init", "1500",
            "--tol-s", "1e-4", "--out", f"{out_root}/ct_gh4169_mlp",
        ],
        "ct_gh4169_fe": [
            PY, "-u", "-m", "epf.ct_xie", "--jump", "100", "--out", f"{out_root}/ct_gh4169_fe",
        ],
        "cts45_fixed_u32d32": _cts_cj("fixed", 45.0, "float32", 4.30, f"{out_root}/cts45_fixed_u32d32"),
        "cts45_fixed_u64d32": _cts_cj("fixed", 45.0, "float64", 4.30, f"{out_root}/cts45_fixed_u64d32"),
        "cts30_amr_u32d32": _cts_cj("amr", 30.0, "float32", 8.50, f"{out_root}/cts30_amr_u32d32"),
        "cts45_amr_u32d32": _cts_cj("amr", 45.0, "float32", 8.50, f"{out_root}/cts45_amr_u32d32"),
        "cts60_amr_u32d32": _cts_cj("amr", 60.0, "float32", 8.50, f"{out_root}/cts60_amr_u32d32"),
        "cts30_amr_u64d32": _cts_cj("amr", 30.0, "float64", 8.50, f"{out_root}/cts30_amr_u64d32"),
        "cts45_amr_u64d32": _cts_cj("amr", 45.0, "float64", 8.50, f"{out_root}/cts45_amr_u64d32"),
        "cts60_amr_u64d32": _cts_cj("amr", 60.0, "float64", 8.50, f"{out_root}/cts60_amr_u64d32"),
        "cts45_amr_cpu_fe": [
            PY, "-u", "-m", "epf.cts_xie", "--backend", "cpu_fe", "--mode", "amr",
            "--beta", "45.0", "--da-pre", "0.30", "--da-mix", "8.50",
            "--alphaT", "3200.0", "--gc-ratio", "0.70", "--out", f"{out_root}/cts45_amr_cpu_fe",
        ],
        "cts45_amr_gpu_fe": [
            PY, "-u", "-m", "epf.cts_xie", "--backend", "gpu_fe", "--mode", "amr",
            "--beta", "45.0", "--da-pre", "0.30", "--da-mix", "8.50",
            "--alphaT", "3200.0", "--gc-ratio", "0.70", "--out", f"{out_root}/cts45_amr_gpu_fe",
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", type=str, default=None)
    ap.add_argument("--out-root", type=str, default="outputs")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args, extra = ap.parse_known_args()

    cases = build_cases(args.out_root)
    if args.list or not args.case:
        for name in cases:
            print(name)
        return

    if args.case not in cases:
        raise SystemExit(f"Unknown case: {args.case}")

    cmd = cases[args.case] + extra
    if args.dry_run:
        print(" ".join(cmd))
        return

    env = dict(os.environ)
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    raise SystemExit(subprocess.call(cmd, cwd=str(ROOT), env=env))


if __name__ == "__main__":
    main()

# gkan-dem-fatigue

> **Status: submitted.** Code accompanying the manuscript submitted to *Computer Methods in Applied Mechanics and Engineering* (CMAME).

Manuscript:

> P. Zhang, K. Tang. *An Accelerated Deep Energy Method for Phase-Field Fatigue Crack Growth: From Elasticity to Cyclic Elastoplasticity*. Submitted to *Computer Methods in Applied Mechanics and Engineering*.

## Overview

This repository provides the core runnable pure dual-network Graph-KAN deep energy method (DEM) solvers and matching finite element (CPU / same-GPU cuDSS) references used in the paper:

- **Pure dual-network variational parameterization:** both displacement and phase-field damage are parameterized by mesh-graph Chebyshev Kolmogorov–Arnold networks (`GKAN`, with optional `--no-kan` Graph-MLP ablation) minimizing the exact P1 discrete energy functional without nodal phase-field solves or nodal polishing.
- **Cycle-to-Cycle Transfer and Adaptive Minimization (CTAM):** criterion-decoupled persistence (CDP), truncated warm-start inner solves (TWI), carried L-BFGS curvature memory (CCM), and incremental warm-start transfer.
- **Elastoplastic CTAM (EP-CTAM) and Cycle-Jump CTAM (CJ-CTAM):** local J2 Voce and Armstrong–Frederick return mapping under the envelope theorem, history-normalized staggered criteria, peak-normalized residual plateau early stopping, conditional midpoint reuse, and selective mixed precision (`u64/d32` and `u32/d32`) with conforming newest-vertex bisection AMR (NVB-AMR).

## Repository Structure

| Path | Description |
|---|---|
| `cyc/` | Core `GKAN` / Graph-MLP architecture, P1 finite-element operators, NVB-AMR, elastic AT2 fatigue formulation, fused L-BFGS, elastic DEM (`dem_carrara.py`) and sparse FEM reference (`direct_carrara.py`) |
| `cases/` | Elastic phase-field fatigue benchmark drivers (`SENT`, `SENS`, `C(T)`, `TPB`) |
| `epf/` | Elastoplastic J2 Voce / Armstrong–Frederick DEM (`gkan_epf.py`, `ctam_epf.py`), GH4169 C(T) dual-network DEM and FEM (`ct_dem.py`, `ct_xie.py`), 550 °C six-hole CTS CJ-CTAM DEM and CPU/GPU FEM (`cts_dem.py`, `cts_xie.py`, `cts_mesh.py`), and CPU/GPU sparse FEM references (`fe_direct.py`, `fe_gpu.py`) |
| `data/` | Base Gmsh meshes and digitized experimental reference curves required to run all benchmarks |
| `reproduce.py` | Unified CLI launcher with exact paper configurations for all benchmarks |

## Installation

Python 3.10 or newer with a CUDA-enabled PyTorch installation is recommended.

```bash
pip install -r requirements.txt
```

Optional reference FEM backends:
- `pypardiso` for multi-core CPU sparse direct reference solves (falls back to `scipy.sparse.linalg.spsolve` if absent).
- `nvmath-python` with NVIDIA `cuDSS` for same-GPU sparse direct FEM reference solves.

## Reproducing Paper Benchmarks

List all available benchmark presets:

```bash
python reproduce.py --list
```

Run individual benchmarks directly:

```bash
# Elastic phase-field fatigue with CTAM (Section 5)
python reproduce.py --case el_sent
python reproduce.py --case el_sens_r0
python reproduce.py --case el_ct
python reproduce.py --case el_tpb

# Elastoplastic phase-field fatigue with EP-CTAM (Section 6.1-6.2)
python reproduce.py --case ep_dent_fp64
python reproduce.py --case ep_sent_fp64
python reproduce.py --case ep_tpb_fp64
python reproduce.py --case ep_fine_sent_u64d32

# Room-temperature GH4169 C(T) experiment, Voce + Armstrong-Frederick (Section 6.3)
python reproduce.py --case ct_gh4169_gkan
python reproduce.py --case ct_gh4169_mlp
python reproduce.py --case ct_gh4169_fe

# 550 C GH4169 six-hole CTS mixed-mode experiment with NVB-AMR and CJ-CTAM (Section 6.4)
python reproduce.py --case cts45_fixed_u32d32
python reproduce.py --case cts45_amr_u32d32
python reproduce.py --case cts45_amr_u64d32
python reproduce.py --case cts30_amr_u64d32
python reproduce.py --case cts60_amr_u64d32
python reproduce.py --case cts45_amr_cpu_fe
python reproduce.py --case cts45_amr_gpu_fe
```

Print the underlying command of any preset without executing it:

```bash
python reproduce.py --case cts45_amr_u32d32 --dry-run
```

## Contact

Keke Tang (kktang@tongji.edu.cn)

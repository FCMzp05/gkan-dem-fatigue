from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sent_carrara as sc


class SENS(sc.Case):
    PREFIX = "sent"
    AMP = 3.0e-3
    HALVE_ON_SYM = False
    CRACK_MEASURE = "dist"
    ARG_DEFAULTS = dict(base_mesh="sym_amr_base", schedule="peak", load_ratio=0, amr=True, amr_mode="damage",
                        amr_ahead=0.02, amr_radius=0.03, amr_h=0.0008, split="spectral", alpha_kind="psi_plus",
                        stop_da=0.6, cycles=5000)

    def boundary(self, nodes):
        x, y = nodes[:, 0], nodes[:, 1]
        tol = 1e-12
        bottom, top = np.abs(y - y.min()) < tol, np.abs(y - y.max()) < tol
        sides = (np.abs(x - x.min()) < tol) | (np.abs(x - x.max()) < tol)
        self.fixed_u = bottom | top
        self.fixed_v = bottom | top | sides
        self.top = np.flatnonzero(top)
        self.height = float(y.max() - y.min())
        self.lift_u = (y - y.min()) / self.height
        self.lift_v = np.zeros(len(nodes))


if __name__ == "__main__":
    sc.main(SENS)

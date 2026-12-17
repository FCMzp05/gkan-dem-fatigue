from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sent_carrara as sc
from cct_carrara import CCT

W = 40.0
S = 4.5 * W
A0_W = 0.45
PAD = 1.0
L0 = 0.2


class TPB(sc.Case):
    PREFIX = "tpb"
    A0 = 0.0
    TIP = (0.0, A0_W * W)
    AMP = 15.0
    FORCE = True
    HALF_MODEL = False
    HALVE_ON_SYM = False
    CRACK_MEASURE = "dist"
    ARG_DEFAULTS = dict(base_mesh="base", schedule="peak", load_ratio=0, amr=True, amr_mode="damage",
                        amr_ahead=5 * L0, amr_radius=5 * L0, amr_h=L0 / 5, stop_da=0.8 * W * (1 - A0_W),
                        cycles=3000, v_ref=0.5)
    material = staticmethod(CCT.material)

    def boundary(self, nodes):
        x, y = nodes[:, 0], nodes[:, 1]
        tol = 1e-9
        bottom, top = np.abs(y) < tol, np.abs(y - W) < tol
        left = bottom & (np.abs(x + 0.5 * S) <= PAD)
        right = bottom & (np.abs(x - 0.5 * S) <= PAD)
        load = top & (np.abs(x) <= PAD)
        self.fixed_v = left | right | load
        self.fixed_u = left
        self.top = np.flatnonzero(load)
        self.height = W
        self.lift_v = -np.clip((0.5 * S - PAD - np.abs(x)) / (0.5 * S - 2 * PAD), 0.0, 1.0)


if __name__ == "__main__":
    sc.main(TPB)

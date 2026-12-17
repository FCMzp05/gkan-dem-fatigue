from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sent_carrara as sc
from cyc.carrara import Golahmar

W = 50.0
A0_W = 0.22
HOLE_R, HOLE_Y = 0.125 * W, 0.275 * W
L0 = 0.2
PIN_ARC_DEG = 10.0


class CCT(sc.Case):
    PREFIX = "cct"
    A0 = A0_W * W
    TIP = (A0_W * W, 0.0)
    AMP = 40.0
    FORCE = True
    HALF_MODEL = False
    HALVE_ON_SYM = False
    CRACK_MEASURE = "dist"
    ARG_DEFAULTS = dict(base_mesh="base", schedule="peak", load_ratio=0, amr=True, amr_mode="damage",
                        amr_ahead=5 * L0, amr_radius=5 * L0, amr_h=L0 / 5, stop_da=0.7 * W * (1 - A0_W),
                        cycles=3000, v_ref=0.1)

    @staticmethod
    def material():
        return Golahmar(E=6000.0, nu=0.22, gc=2.28, l0=L0, alpha_T=0.95, split="spectral", alpha_kind="psi_plus",
                        plane="stress")

    def boundary(self, nodes):
        x, y = nodes[:, 0], nodes[:, 1]
        arc = HOLE_R * np.cos(np.radians(PIN_ARC_DEG)) - 1e-9
        upper = (np.abs(np.hypot(x, y - HOLE_Y) - HOLE_R) < 1e-6) & (y - HOLE_Y >= arc)
        lower = (np.abs(np.hypot(x, y + HOLE_Y) - HOLE_R) < 1e-6) & (-HOLE_Y - y >= arc)
        self.fixed_v = upper | lower
        self.fixed_u = lower
        self.top = np.flatnonzero(upper)
        self.height = 2 * HOLE_Y
        self.lift_v = np.clip((y + HOLE_Y - HOLE_R) / (2 * (HOLE_Y - HOLE_R)), 0.0, 1.0)


if __name__ == "__main__":
    sc.main(CCT)

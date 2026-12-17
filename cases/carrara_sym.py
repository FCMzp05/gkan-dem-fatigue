from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sent_carrara as sc
from cct_carrara import CCT, HOLE_R, HOLE_Y, PIN_ARC_DEG
from tpb_carrara import PAD, S, TPB, W


class TPBHalf(TPB):
    AMP = TPB.AMP / 2
    HALF_MODEL = True
    ARG_DEFAULTS = {**TPB.ARG_DEFAULTS, "base_mesh": "half_base"}

    def boundary(self, nodes):
        x, y = nodes[:, 0], nodes[:, 1]
        tol = 1e-9
        assert x.min() >= -tol
        bottom, top = np.abs(y) < tol, np.abs(y - W) < tol
        support = bottom & (np.abs(x - 0.5 * S) <= PAD)
        load = top & (x <= PAD)
        self.fixed_v = support | load
        self.fixed_u = np.abs(x) < tol
        self.top = np.flatnonzero(load)
        self.height = W
        self.lift_v = -np.clip((0.5 * S - PAD - np.abs(x)) / (0.5 * S - 2 * PAD), 0.0, 1.0)


class TPBSym(TPB):
    ARG_DEFAULTS = {**TPB.ARG_DEFAULTS, "base_mesh": "sym_base"}

    def boundary(self, nodes):
        super().boundary(nodes)
        x, y = nodes[:, 0], nodes[:, 1]
        centre = (np.abs(x) < 1e-9) & (np.abs(y - W) < 1e-9)
        assert centre.sum() == 1
        self.fixed_u = centre


class CCTHalf(CCT):
    HALF_MODEL = True
    ARG_DEFAULTS = {**CCT.ARG_DEFAULTS, "base_mesh": "half_base"}

    def boundary(self, nodes):
        x, y = nodes[:, 0], nodes[:, 1]
        assert y.min() >= -1e-9
        arc = HOLE_R * np.cos(np.radians(PIN_ARC_DEG)) - 1e-9
        upper = (np.abs(np.hypot(x, y - HOLE_Y) - HOLE_R) < 1e-6) & (y - HOLE_Y >= arc)
        ligament = (np.abs(y) < 1e-9) & (x >= self.A0 - 1e-9)
        self.fixed_v = upper | ligament
        self.fixed_u = upper.copy()
        self.top = np.flatnonzero(upper)
        self.height = HOLE_Y
        self.lift_v = np.clip(y / (HOLE_Y - HOLE_R), 0.0, 1.0)


class CCTSym(CCT):
    ARG_DEFAULTS = {**CCT.ARG_DEFAULTS, "base_mesh": "sym_base"}

    def boundary(self, nodes):
        super().boundary(nodes)
        self.fixed_u = self.fixed_v.copy()


FIX = dict(amr=False)
CASES = {"tpb_half": TPBHalf, "tpb_sym": TPBSym, "cct_half": CCTHalf, "cct_sym": CCTSym,
         "tpb_symfix": type("TPBSymFix", (TPBSym,), dict(ARG_DEFAULTS={**TPBSym.ARG_DEFAULTS, **FIX, "mesh": "symfix"})),
         "cct_symfix": type("CCTSymFix", (CCTSym,), dict(ARG_DEFAULTS={**CCTSym.ARG_DEFAULTS, **FIX, "mesh": "symfix"})),
         "tpb_origfix": type("TPBOrigFix", (TPB,), dict(ARG_DEFAULTS={**TPB.ARG_DEFAULTS, **FIX, "mesh": "origfix"})),
         "cct_origfix": type("CCTOrigFix", (CCT,), dict(ARG_DEFAULTS={**CCT.ARG_DEFAULTS, **FIX, "mesh": "origfix"}))}

if __name__ == "__main__":
    sc.main(CASES[sys.argv.pop(1)])

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from decimal import Decimal, getcontext
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

getcontext().prec = 50

CTS_PIN_CENTERS: Tuple[Tuple[float, float], ...] = (
    (10.0, 49.0),
    (20.0, 49.0),
    (30.0, 49.0),
    (10.0, 7.0),
    (20.0, 7.0),
    (30.0, 7.0),
)

DEFAULT_PACK_DIR = Path(__file__).resolve().parents[1] / "data" / "cts_gh4169"
DEFAULT_MESH_DIR = DEFAULT_PACK_DIR
DEFAULT_REF_DIR = DEFAULT_PACK_DIR


def _ekey(a: int, b: int) -> Tuple[int, int]:
    return (a, b) if a < b else (b, a)


def _tri_area(xy: List[Tuple[float, float]], a: int, b: int, c: int) -> float:
    ax, ay = xy[a]
    bx, by = xy[b]
    cx, cy = xy[c]
    return 0.5 * ((bx - ax) * (cy - ay) - (cx - ax) * (by - ay))


def _dist2(p: Tuple[float, float], q: Tuple[float, float]) -> float:
    dx = p[0] - q[0]
    dy = p[1] - q[1]
    return dx * dx + dy * dy


class NVBGrid:


    def __init__(
        self,
        xy: List[Tuple[float, float]],
        tris_raw: Sequence[Tuple[int, int, int]],
        labels: Optional[Dict[Tuple[int, int], Tuple[int, float]]] = None,
    ):
        self.xy: List[Tuple[float, float]] = [(float(p[0]), float(p[1])) for p in xy]
        n0 = len(self.xy)
        self.birth: List[Tuple[int, int]] = [(-1, -1)] * n0
        self.tris: List[Tuple[int, int, int]] = []
        self.active: List[bool] = []
        self.parent: List[int] = []
        self.emid: Dict[Tuple[int, int], int] = {}
        self.label: Dict[Tuple[int, int], Tuple[int, float]] = dict(labels or {})
        self.edge_owner: Dict[Tuple[int, int], List[int]] = {}

        for a, b, c in tris_raw:
            t = [int(a), int(b), int(c)]
            if _tri_area(self.xy, t[0], t[1], t[2]) < 0.0:
                t[1], t[2] = t[2], t[1]
            lens = (
                _dist2(self.xy[t[0]], self.xy[t[1]]),
                _dist2(self.xy[t[1]], self.xy[t[2]]),
                _dist2(self.xy[t[2]], self.xy[t[0]]),
            )
            k = int(np.argmax(lens))
            tri = (t[(k + 2) % 3], t[k], t[(k + 1) % 3])
            idx = len(self.tris)
            self.tris.append(tri)
            self.active.append(True)
            self.parent.append(-1)
            self._register_edges(idx, tri)

    def _register_edges(self, tid: int, tri: Tuple[int, int, int]) -> None:
        a, b, c = tri
        for u, v in ((a, b), (b, c), (c, a)):
            ek = _ekey(u, v)
            lst = self.edge_owner.get(ek)
            if lst is None:
                self.edge_owner[ek] = [tid]
            else:
                lst.append(tid)

    def _unregister_edges(self, tid: int, tri: Tuple[int, int, int]) -> None:
        a, b, c = tri
        for u, v in ((a, b), (b, c), (c, a)):
            ek = _ekey(u, v)
            lst = self.edge_owner.get(ek)
            if lst is not None:
                try:
                    lst.remove(tid)
                except ValueError:
                    pass
                if not lst:
                    del self.edge_owner[ek]

    def active_indices(self) -> List[int]:
        return [i for i, a in enumerate(self.active) if a]

    def _neighbor_across(self, tid: int, u: int, v: int) -> int:
        ek = _ekey(u, v)
        lst = self.edge_owner.get(ek)
        if not lst:
            return -1
        for other in lst:
            if other != tid and self.active[other]:
                return other
        return -1

    def _get_midpoint(self, u: int, v: int) -> int:
        ek = _ekey(u, v)
        mid = self.emid.get(ek)
        if mid is not None:
            return mid
        xu, yu = self.xy[u]
        xv, yv = self.xy[v]
        mx, my = 0.5 * (xu + xv), 0.5 * (yu + yv)
        mid = len(self.xy)
        self.xy.append((mx, my))
        self.birth.append(ek)
        self.emid[ek] = mid
        if ek in self.label:
            lab = self.label[ek]
            self.label[_ekey(u, mid)] = lab
            self.label[_ekey(mid, v)] = lab
            del self.label[ek]
        return mid

    def _bisect_recursive(self, tid: int) -> None:
        if not self.active[tid]:
            return
        stack = [tid]
        while stack:
            cur = stack[-1]
            if not self.active[cur]:
                stack.pop()
                continue
            v0, v1, v2 = self.tris[cur]
            nb = self._neighbor_across(cur, v1, v2)
            if nb >= 0:
                nv0, nv1, nv2 = self.tris[nb]
                if _ekey(nv1, nv2) != _ekey(v1, v2):
                    stack.append(nb)
                    continue
            stack.pop()
            mid = self._get_midpoint(v1, v2)
            self._split_one(cur, mid)
            if nb >= 0 and self.active[nb]:
                self._split_one(nb, mid)

    def _split_one(self, tid: int, mid: int) -> None:
        v0, v1, v2 = self.tris[tid]
        self.active[tid] = False
        self._unregister_edges(tid, (v0, v1, v2))
        c1 = (mid, v0, v1)
        c2 = (mid, v2, v0)
        for ch in (c1, c2):
            cid = len(self.tris)
            self.tris.append(ch)
            self.active.append(True)
            self.parent.append(tid)
            self._register_edges(cid, ch)

    def refine(self, marked_active_ids: Sequence[int]) -> int:

        n_before = len(self.xy)
        for tid in marked_active_ids:
            if 0 <= tid < len(self.active) and self.active[tid]:
                self._bisect_recursive(tid)
        return len(self.xy) - n_before

    def transfer_nodal(self, u_old: np.ndarray) -> np.ndarray:

        n_old = u_old.shape[0]
        n_new = len(self.xy)
        if n_new == n_old:
            return u_old.copy()
        shape = (n_new,) + u_old.shape[1:]
        out = np.empty(shape, dtype=u_old.dtype)
        out[:n_old] = u_old
        for i in range(n_old, n_new):
            a, b = self.birth[i]
            out[i] = 0.5 * (out[a] + out[b])
        return out

    def transfer_active_cells(
        self, old_keys: Sequence[int], new_keys: Sequence[int], arr_old: np.ndarray
    ) -> np.ndarray:

        key_to_pos = {k: i for i, k in enumerate(old_keys)}
        shape = (len(new_keys),) + arr_old.shape[1:]
        out = np.empty(shape, dtype=arr_old.dtype)
        parent = self.parent
        for j, k in enumerate(new_keys):
            cur = k
            while cur not in key_to_pos:
                cur = parent[cur]
                if cur < 0:
                    raise RuntimeError(f"Lineage broken for cell {k}")
            out[j] = arr_old[key_to_pos[cur]]
        return out

    def quality(self) -> Dict[str, float]:

        hanging = 0
        flips = 0
        min_ang = 180.0
        for tid, act in enumerate(self.active):
            if not act:
                continue
            a, b, c = self.tris[tid]
            if _tri_area(self.xy, a, b, c) <= 0.0:
                flips += 1
            for u, v in ((a, b), (b, c), (c, a)):
                if _ekey(u, v) in self.emid:
                    hanging += 1
            p0, p1, p2 = self.xy[a], self.xy[b], self.xy[c]
            l0 = math.sqrt(_dist2(p1, p2))
            l1 = math.sqrt(_dist2(p2, p0))
            l2 = math.sqrt(_dist2(p0, p1))
            for la, lb, lc in ((l0, l1, l2), (l1, l2, l0), (l2, l0, l1)):
                cs = max(-1.0, min(1.0, (lb * lb + lc * lc - la * la) / max(2.0 * lb * lc, 1e-30)))
                ang = math.degrees(math.acos(cs))
                if ang < min_ang:
                    min_ang = ang
        return {"hanging": hanging, "flips": flips, "min_angle_deg": min_ang}


def load_gmsh22_to_nvb(msh_path: str | Path) -> NVBGrid:

    lines = Path(msh_path).read_text(encoding="utf-8").splitlines()
    i_n = lines.index("$Nodes")
    n_nodes = int(lines[i_n + 1].strip())
    id_map: Dict[int, int] = {}
    xy: List[Tuple[float, float]] = []
    for k in range(n_nodes):
        parts = lines[i_n + 2 + k].split()
        nid = int(parts[0])
        id_map[nid] = k
        xy.append((float(parts[1]), float(parts[2])))

    i_e = lines.index("$Elements")
    n_elems = int(lines[i_e + 1].strip())
    labels: Dict[Tuple[int, int], Tuple[int, float]] = {}
    tri_rows: List[Tuple[int, int, int]] = []
    for k in range(n_elems):
        parts = lines[i_e + 2 + k].split()
        etype = int(parts[1])
        ntags = int(parts[2])
        phys = int(parts[3]) if ntags >= 1 else 0
        off = 3 + ntags
        if etype == 1:
            a = id_map[int(parts[off])]
            b = id_map[int(parts[off + 1])]
            labels[_ekey(a, b)] = (phys, 0.0)
        elif etype == 2:
            a = id_map[int(parts[off])]
            b = id_map[int(parts[off + 1])]
            c = id_map[int(parts[off + 2])]
            tri_rows.append((a, b, c))

    gr = NVBGrid(xy, tri_rows, labels)
    q = gr.quality()
    if q["hanging"] != 0 or q["flips"] != 0:
        raise RuntimeError(f"Loaded mesh quality check failed: {q}")
    return gr


def make_fixed_fine_9k8_mesh(base_msh: str | Path | None = None, hmin: float = 0.135) -> NVBGrid:

    if base_msh is None:
        base_msh = DEFAULT_MESH_DIR / "isotropic_cts_a218.msh"
    gr = load_gmsh22_to_nvb(base_msh)
    for _ in range(12):
        act = gr.active_indices()
        marked = []
        for tid in act:
            a, b, c = gr.tris[tid]
            pa, pb, pc = gr.xy[a], gr.xy[b], gr.xy[c]
            cx = (pa[0] + pb[0] + pc[0]) / 3.0
            cy = (pa[1] + pb[1] + pc[1]) / 3.0
            in_box = (19.5 <= cx <= 30.5) and (25.5 <= cy <= 36.5)
            if not in_box:
                continue
            hmax = math.sqrt(max(_dist2(pa, pb), _dist2(pb, pc), _dist2(pc, pa)))
            if hmax > hmin * 1.41421356237:
                marked.append(tid)
        if not marked:
            break
        gr.refine(marked)
    return gr


@dataclass
class P1Mesh:
    n_nodes: int
    n_elems: int
    x: np.ndarray
    y: np.ndarray
    sd: np.ndarray
    area: np.ndarray
    gx: np.ndarray
    gy: np.ndarray
    hmax: np.ndarray
    fixed_u: np.ndarray
    free_u: np.ndarray
    keys: List[int]
    cx: np.ndarray = field(init=False)
    cy: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.cx = self.x[self.sd].mean(axis=1)
        self.cy = self.y[self.sd].mean(axis=1)


def build_p1_mesh(gr: NVBGrid, fixed_dofs: Sequence[int]) -> P1Mesh:
    nn = len(gr.xy)
    xy = np.asarray(gr.xy, dtype=np.float64)
    x = xy[:, 0].copy()
    y = xy[:, 1].copy()
    keys = gr.active_indices()
    ne = len(keys)
    sd = np.array([gr.tris[k] for k in keys], dtype=np.int64)

    x0, x1, x2 = x[sd[:, 0]], x[sd[:, 1]], x[sd[:, 2]]
    y0, y1, y2 = y[sd[:, 0]], y[sd[:, 1]], y[sd[:, 2]]
    det2 = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    if np.any(det2 <= 0.0):
        raise RuntimeError(f"Non-positive element area detected: min det2={det2.min()}")
    area = 0.5 * det2
    inv2 = 1.0 / det2
    gx = np.stack([(y1 - y2) * inv2, (y2 - y0) * inv2, (y0 - y1) * inv2], axis=1)
    gy = np.stack([(x2 - x1) * inv2, (x0 - x2) * inv2, (x1 - x0) * inv2], axis=1)

    l01 = np.hypot(x1 - x0, y1 - y0)
    l12 = np.hypot(x2 - x1, y2 - y1)
    l20 = np.hypot(x0 - x2, y0 - y2)
    hmax = np.maximum(np.maximum(l01, l12), l20)

    fixed_u = np.array(sorted(set(int(d) for d in fixed_dofs)), dtype=np.int64)
    mask = np.ones(2 * nn, dtype=bool)
    mask[fixed_u] = False
    free_u = np.nonzero(mask)[0].astype(np.int64)
    return P1Mesh(
        n_nodes=nn,
        n_elems=ne,
        x=x,
        y=y,
        sd=sd,
        area=area,
        gx=gx,
        gy=gy,
        hmax=hmax,
        fixed_u=fixed_u,
        free_u=free_u,
        keys=keys,
    )


def nvb_mark_hcf(
    mesh: P1Mesh,
    d: np.ndarray,
    p: np.ndarray,
    hmin: float = 0.14,
    halo: float = 1.1,
    d_thresh: float = 0.08,
    p_thresh: float = 1.5e-2,
) -> List[int]:

    dmax = d[mesh.sd].max(axis=1)
    seed_mask = (dmax > d_thresh) | (p > p_thresh)
    if not np.any(seed_mask):
        return []
    sx = mesh.cx[seed_mask]
    sy = mesh.cy[seed_mask]
    cand_idx = np.nonzero(mesh.hmax > hmin * (1.0 + 1e-12))[0]
    if cand_idx.size == 0:
        return []
    cx = mesh.cx[cand_idx]
    cy = mesh.cy[cand_idx]
    in_bb = (
        (cx >= sx.min() - halo)
        & (cx <= sx.max() + halo)
        & (cy >= sy.min() - halo)
        & (cy <= sy.max() + halo)
    )
    cand_idx = cand_idx[in_bb]
    if cand_idx.size == 0:
        return []
    cx = mesh.cx[cand_idx]
    cy = mesh.cy[cand_idx]
    halo2 = halo * halo
    marked_keys: List[int] = []
    chunk = 512
    for i0 in range(0, cand_idx.size, chunk):
        sl = slice(i0, i0 + chunk)
        dx = cx[sl, None] - sx[None, :]
        dy = cy[sl, None] - sy[None, :]
        hit = np.any(dx * dx + dy * dy <= halo2, axis=1)
        for local_i in np.nonzero(hit)[0]:
            marked_keys.append(mesh.keys[int(cand_idx[i0 + local_i])])
    return marked_keys


def nvb_pre_refine_tip(
    gr: NVBGrid,
    tip_xy: Tuple[float, float],
    hmin: float = 0.14,
    halo: float = 1.1,
    max_passes: int = 6,
) -> int:

    tx, ty = float(tip_xy[0]), float(tip_xy[1])
    total_added = 0
    halo2 = halo * halo
    for _ in range(max_passes):
        mesh = build_p1_mesh(gr, [])
        dist2 = (mesh.cx - tx) ** 2 + (mesh.cy - ty) ** 2
        idx = np.nonzero((dist2 <= halo2) & (mesh.hmax > hmin * (1.0 + 1e-12)))[0]
        if idx.size == 0:
            break
        targets = [mesh.keys[int(i)] for i in idx]
        added = gr.refine(targets)
        total_added += added
        if added <= 0:
            break
    return total_added


def _solve_3x3_decimal(A: List[List[Decimal]], b: List[Decimal]) -> List[Decimal]:

    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(M[r][col]))
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
        diag = M[col][col]
        for r in range(col + 1, 3):
            fac = M[r][col] / diag
            for c in range(col, 4):
                M[r][c] -= fac * M[col][c]
    x = [Decimal(0)] * 3
    for r in (2, 1, 0):
        s = M[r][3]
        for c in range(r + 1, 3):
            s -= M[r][c] * x[c]
        x[r] = s / M[r][r]
    return x


def compile_6hole_cts(
    gr: NVBGrid,
    beta_deg: float,
    P_max_per_B: float = 1000.0,
) -> Tuple[P1Mesh, np.ndarray, float]:

    nn = len(gr.xy)
    ia_list = [i for i, p in enumerate(gr.xy) if math.hypot(p[0] - 40.0, p[1] - 28.0) < 1e-7]
    ib_list = [i for i, p in enumerate(gr.xy) if math.hypot(p[0] - 40.0, p[1] - 56.0) < 1e-7]
    if len(ia_list) != 1 or len(ib_list) != 1:
        raise RuntimeError(
            f"Expected unique support nodes at (40,28) and (40,56), got {ia_list}, {ib_list}"
        )
    ia, ib = ia_list[0], ib_list[0]
    fixed = [2 * ia, 2 * ia + 1, 2 * ib]
    mesh = build_p1_mesh(gr, fixed)

    rad = math.radians(beta_deg)
    p2 = P_max_per_B * math.sin(rad)
    half = 0.5 * P_max_per_B * math.cos(rad)
    p1 = half + 1.05 * p2
    p3 = half - 1.05 * p2
    pin_vecs = (
        (0.0, p1),
        (-p2, 0.0),
        (0.0, p3),
        (0.0, -p3),
        (p2, 0.0),
        (0.0, -p1),
    )

    fb_x = [Decimal(0)] * nn
    fb_y = [Decimal(0)] * nn
    for j in range(6):
        tag_j = 101 + j
        cx_d = Decimal(repr(CTS_PIN_CENTERS[j][0]))
        cy_d = Decimal(repr(CTS_PIN_CENTERS[j][1]))
        w_map: Dict[int, float] = {}
        n_seg = 0
        for (a, b), (tg, _) in gr.label.items():
            if tg != tag_j:
                continue
            n_seg += 1
            xa, ya = gr.xy[a]
            xb, yb = gr.xy[b]
            L = math.hypot(xb - xa, yb - ya)
            w_map[a] = w_map.get(a, 0.0) + 0.5 * L
            w_map[b] = w_map.get(b, 0.0) + 0.5 * L
        if n_seg < 12:
            raise RuntimeError(f"Hole {j+1} (tag {tag_j}) missing segments: got {n_seg}")
        nodes = sorted(w_map.keys())
        ww = [Decimal(repr(w_map[nid])) for nid in nodes]
        sw = sum(ww, Decimal(0))
        ww = [w / sw for w in ww]

        c1 = [Decimal(repr(gr.xy[nid][0])) - cx_d for nid in nodes]
        c2 = [Decimal(repr(gr.xy[nid][1])) - cy_d for nid in nodes]
        m = len(nodes)
        s_x = sum(c1, Decimal(0))
        s_y = sum(c2, Decimal(0))
        s_xx = sum((v * v for v in c1), Decimal(0))
        s_xy = sum((c1[k] * c2[k] for k in range(m)), Decimal(0))
        s_yy = sum((v * v for v in c2), Decimal(0))
        G = [
            [Decimal(m), s_x, s_y],
            [s_x, s_xx, s_xy],
            [s_y, s_xy, s_yy],
        ]
        cw0 = sum(ww, Decimal(0))
        cw1 = sum((c1[k] * ww[k] for k in range(m)), Decimal(0))
        cw2 = sum((c2[k] * ww[k] for k in range(m)), Decimal(0))
        rhs = [Decimal(1) - cw0, -cw1, -cw2]
        lam = _solve_3x3_decimal(G, rhs)
        fx_d = Decimal(repr(pin_vecs[j][0]))
        fy_d = Decimal(repr(pin_vecs[j][1]))
        for k, nid in enumerate(nodes):
            wk = ww[k] + lam[0] + lam[1] * c1[k] + lam[2] * c2[k]
            fb_x[nid] += fx_d * wk
            fb_y[nid] += fy_d * wk

    f_ext = np.zeros(2 * nn, dtype=np.float64)
    for i in range(nn):
        f_ext[2 * i] = float(fb_x[i])
        f_ext[2 * i + 1] = float(fb_y[i])

    fx = f_ext[0::2]
    fy = f_ext[1::2]
    net_fx = float(np.sum(fx))
    net_fy = float(np.sum(fy))
    net_m = float(np.sum((mesh.x - 20.0) * fy - (mesh.y - 28.0) * fx))
    bal = max(abs(net_fx), abs(net_fy), abs(net_m))
    if bal >= 1e-10:
        raise RuntimeError(f"6-hole load not self-equilibrated: bal={bal:.3e}")
    return mesh, f_ext, bal


def richard_cts_sif(
    beta_deg: float, a: float, P_per_B: float = 1000.0, W: float = 40.0
) -> Dict[str, float]:

    t = a / (W - a)
    rad = math.radians(beta_deg)
    sc = (P_per_B / W) * math.sqrt(math.pi * a) / (1.0 - a / W)
    KI = sc * math.cos(rad) * math.sqrt((0.26 + 2.65 * t) / (1.0 + 0.55 * t - 0.08 * t * t))
    KII = -sc * math.sin(rad) * math.sqrt((-0.23 + 1.40 * t) / (1.0 - 0.67 * t + 2.08 * t * t))
    Keq = math.hypot(KI, KII)
    th = 2.0 * math.atan2(-2.0 * KII, KI + math.sqrt(KI * KI + 8.0 * KII * KII))
    v = th / math.pi
    cs = math.cos(th) ** 2
    mixed = (1.0 + 3.0 * cs) * KI * KI + 4.0 * math.sin(2.0 * th) * KI * (-KII) + (9.0 - 5.0 * cs) * KII * KII
    KH = math.sqrt(4.0 / ((3.0 + cs) ** 2) * (((1.0 - v) / (1.0 + v)) ** v) * mixed)
    return {"KI": KI, "KII": KII, "Keq": Keq, "KH": KH, "th_deg": math.degrees(th)}


@dataclass
class CrackSkeleton:
    pts: np.ndarray
    s: np.ndarray
    arc: float
    chord: float
    tip: Tuple[float, float]
    angle_1_3: float
    angle_05_2: float


def _fit_kink_angle(pts: np.ndarray, s: np.ndarray, smin: float, smax: float) -> float:
    mask = (s >= smin) & (s <= smax)
    if np.count_nonzero(mask) < 3:
        return float("nan")
    xs = pts[mask, 0]
    ys = pts[mask, 1]
    xm, ym = xs.mean(), ys.mean()
    sxx = float(np.sum((xs - xm) ** 2))
    if sxx <= 1e-12:
        return 90.0
    slope = float(np.sum((xs - xm) * (ys - ym)) / sxx)
    return math.degrees(math.atan(slope))


def extract_cts_skeleton(
    mesh: P1Mesh,
    d: np.ndarray,
    origin: Tuple[float, float],
    level: float = 0.5,
    dr: float = 0.15,
) -> CrackSkeleton:

    ox, oy = float(origin[0]), float(origin[1])
    sd = mesh.sd
    pts_list = []
    for i0, i1 in ((0, 1), (1, 2), (2, 0)):
        a = sd[:, i0]
        b = sd[:, i1]
        da = d[a] - level
        db = d[b] - level
        cross = (da * db <= 0.0) & (np.abs(da - db) > 1e-14)
        if not np.any(cross):
            continue
        aa = a[cross]
        bb = b[cross]
        t = (level - d[aa]) / (d[bb] - d[aa])
        px = mesh.x[aa] + t * (mesh.x[bb] - mesh.x[aa])
        py = mesh.y[aa] + t * (mesh.y[bb] - mesh.y[aa])
        fwd = px >= ox - 0.02
        if np.any(fwd):
            pts_list.append(np.stack([px[fwd], py[fwd]], axis=1))

    if not pts_list:
        pts0 = np.array([[ox, oy]], dtype=np.float64)
        return CrackSkeleton(pts0, np.array([0.0]), 0.0, 0.0, (ox, oy), float("nan"), float("nan"))

    raw = np.vstack(pts_list)
    rs = np.hypot(raw[:, 0] - ox, raw[:, 1] - oy)
    rmax = float(rs.max())
    if rmax < 0.02:
        pts0 = np.array([[ox, oy]], dtype=np.float64)
        return CrackSkeleton(pts0, np.array([0.0]), 0.0, 0.0, (ox, oy), float("nan"), float("nan"))

    nbins = max(1, int(math.ceil(rmax / dr)))
    spine: List[Tuple[float, float]] = [(ox, oy)]
    for b in range(1, nbins + 1):
        rlo = (b - 1) * dr
        rhi = b * dr + 0.05
        sel = (rs >= rlo) & (rs <= rhi)
        if np.any(sel):
            spine.append((float(raw[sel, 0].mean()), float(raw[sel, 1].mean())))

    order = np.argsort(rs)
    k3 = min(3, order.size)
    top3 = raw[order[-k3:]]
    tip = (float(top3[:, 0].mean()), float(top3[:, 1].mean()))
    if math.hypot(tip[0] - spine[-1][0], tip[1] - spine[-1][1]) > 0.01:
        spine.append(tip)

    pts = np.asarray(spine, dtype=np.float64)
    diffs = np.diff(pts, axis=0)
    ds = np.hypot(diffs[:, 0], diffs[:, 1])
    s = np.concatenate([[0.0], np.cumsum(ds)])
    arc = float(s[-1])
    chord = math.hypot(pts[-1, 0] - ox, pts[-1, 1] - oy)
    ang13 = _fit_kink_angle(pts, s, 1.0, 3.0)
    ang052 = _fit_kink_angle(pts, s, 0.5, 2.0)
    return CrackSkeleton(pts=pts, s=s, arc=arc, chord=chord, tip=tip, angle_1_3=ang13, angle_05_2=ang052)


def save_skeleton_csv(sk: CrackSkeleton, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["x", "y", "s"])
        for (px, py), si in zip(sk.pts, sk.s):
            w.writerow([f"{px:.6f}", f"{py:.6f}", f"{si:.6f}"])


def load_xie2022_exp(beta_deg: float, ref_dir: Path = DEFAULT_REF_DIR) -> Dict[str, np.ndarray]:

    csv_path = ref_dir / "xie2022_cts_exp_aN_and_paths.csv"
    if not csv_path.exists():
        return {"N": np.array([]), "da": np.array([]), "path_xy": np.empty((0, 2))}
    b_int = int(round(beta_deg))
    n_list, da_list, px_list, py_list = [], [], [], []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                ang = int(round(float(row["angle_deg"])))
            except (KeyError, ValueError):
                continue
            if ang != b_int:
                continue
            fig = row.get("figure", "").strip()
            if fig == "5":
                n_val = row.get("N_cycles_protocol", "").strip()
                da_val = row.get("extension_from_precrack_mm", "").strip()
                if n_val and da_val:
                    n_list.append(float(n_val))
                    da_list.append(float(da_val))
            elif fig == "18":
                xv = row.get("x_global_mm", "").strip()
                yv = row.get("y_global_mm", "").strip()
                if xv and yv:
                    px_list.append(float(xv))
                    py_list.append(float(yv))
    out: Dict[str, np.ndarray] = {
        "N": np.asarray(n_list, dtype=np.float64),
        "da": np.asarray(da_list, dtype=np.float64),
        "path_xy": np.column_stack([px_list, py_list]) if px_list else np.empty((0, 2), dtype=np.float64),
    }
    if out["da"].size > 1:
        order = np.argsort(out["da"])
        out["da"] = out["da"][order]
        out["N"] = out["N"][order]
    return out


def compute_exp_metrics(
    beta_deg: float,
    sim_N_mixed: np.ndarray,
    sim_arc: np.ndarray,
    sk: CrackSkeleton,
    ref_dir: Path = DEFAULT_REF_DIR,
) -> Dict[str, float]:

    exp = load_xie2022_exp(beta_deg, ref_dir)
    res: Dict[str, float] = {
        "exp_life_mape_pct": float("nan"),
        "exp_path_mean_mm": float("nan"),
        "exp_path_max_mm": float("nan"),
    }
    if exp["da"].size >= 2 and sim_arc.size >= 2:
        mono_a = np.maximum.accumulate(sim_arc)
        keep = np.concatenate([[True], np.diff(mono_a) > 1e-9])
        sa = mono_a[keep]
        sn = sim_N_mixed[keep]
        if sa.size >= 2:
            lo = max(0.5, float(sa[0]))
            hi = min(float(sa[-1]), float(exp["da"][-1]))
            sel = (exp["da"] >= lo) & (exp["da"] <= hi) & (exp["N"] > 0.0)
            if np.any(sel):
                n_pred = np.interp(exp["da"][sel], sa, sn)
                rel = np.abs(n_pred - exp["N"][sel]) / exp["N"][sel]
                res["exp_life_mape_pct"] = float(100.0 * np.mean(rel))
    if exp["path_xy"].shape[0] >= 2 and sk.pts.shape[0] >= 2:
        ex = exp["path_xy"]
        xmax = float(sk.pts[:, 0].max())
        xmin = float(sk.pts[:, 0].min())
        sel = (ex[:, 0] >= xmin) & (ex[:, 0] <= xmax)
        if np.any(sel):
            q = ex[sel]
            p0 = sk.pts[:-1]
            p1 = sk.pts[1:]
            seg = p1 - p0
            seg_len2 = np.maximum(np.sum(seg * seg, axis=1), 1e-24)
            dists = []
            for pt in q:
                t = np.clip(np.sum((pt - p0) * seg, axis=1) / seg_len2, 0.0, 1.0)
                proj = p0 + t[:, None] * seg
                dists.append(float(np.min(np.hypot(pt[0] - proj[:, 0], pt[1] - proj[:, 1]))))
            res["exp_path_mean_mm"] = float(np.mean(dists))
            res["exp_path_max_mm"] = float(np.max(dists))
    return res


def compare_skeleton_paths(sk: CrackSkeleton, ref_csv: str | Path) -> Tuple[Optional[float], Optional[float]]:

    p = Path(ref_csv)
    if not p.exists() or sk.pts.shape[0] < 2:
        return None, None
    rows = []
    with p.open("r", encoding="utf-8") as f:
        hdr = f.readline()
        for line in f:
            parts = line.strip().split(",")
            if len(parts) >= 2:
                rows.append((float(parts[0]), float(parts[1])))
    if len(rows) < 2:
        return None, None
    ref_pts = np.asarray(rows, dtype=np.float64)
    p0 = ref_pts[:-1]
    p1 = ref_pts[1:]
    seg = p1 - p0
    seg_len2 = np.maximum(np.sum(seg * seg, axis=1), 1e-24)
    xmax = float(min(sk.pts[:, 0].max(), ref_pts[:, 0].max()))
    xmin = float(max(sk.pts[:, 0].min(), ref_pts[:, 0].min()))
    sel = (sk.pts[:, 0] >= xmin - 1e-6) & (sk.pts[:, 0] <= xmax + 1e-6)
    q = sk.pts[sel] if np.any(sel) else sk.pts
    dists = []
    for pt in q:
        t = np.clip(np.sum((pt - p0) * seg, axis=1) / seg_len2, 0.0, 1.0)
        proj = p0 + t[:, None] * seg
        dists.append(float(np.min(np.hypot(pt[0] - proj[:, 0], pt[1] - proj[:, 1]))))
    return float(np.mean(dists)), float(np.max(dists))


def json_sanitize(obj: Any) -> Any:

    if isinstance(obj, dict):
        return {k: json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_sanitize(v) for v in obj]
    if isinstance(obj, float) and (not math.isfinite(obj)):
        return None
    return obj

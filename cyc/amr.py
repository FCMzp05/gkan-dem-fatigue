from __future__ import annotations

import numpy as np


def band_refinement(a0, back, front, band, fine, h):

    zone = lambda c: (c[:, 0] >= a0 - back) & (c[:, 0] <= front) & (np.abs(c[:, 1]) <= band)
    size = lambda c: np.where(np.abs(c[:, 1]) <= fine, h, 2*h)
    return zone, size


def init_refinement_edge(nodes, tris):

    p = nodes[tris]
    ln = np.stack([np.linalg.norm(p[:, 1] - p[:, 0], axis=1), np.linalg.norm(p[:, 2] - p[:, 1], axis=1),
                   np.linalg.norm(p[:, 0] - p[:, 2], axis=1)], 1)
    k = np.argmax(ln, 1)
    idx = (np.arange(3)[None, :] + k[:, None]) % 3
    return np.take_along_axis(tris, idx, 1)


def _edges(tris):
    e = np.stack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], 1)
    key = np.sort(e, 2).reshape(-1, 2)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    return uniq, inv.reshape(-1, 3)


def bisect(nodes, tris, marked):

    uniq, eid = _edges(tris)
    split = np.zeros(len(uniq), bool)
    split[eid[marked, 0]] = True
    while True:
        need = split[eid].any(1) & ~split[eid[:, 0]]
        if not need.any():
            break
        split[eid[need, 0]] = True
    sid = np.flatnonzero(split)
    mid_of = -np.ones(len(uniq), np.int64)
    mid_of[sid] = len(nodes) + np.arange(len(sid))
    mid = uniq[sid]
    nodes = np.concatenate([nodes, nodes[mid].mean(1)])

    keep = ~split[eid[:, 0]]
    out, par = [tris[keep]], [np.flatnonzero(keep)]
    e1 = np.flatnonzero(~keep)
    t, m = tris[e1], mid_of[eid[e1, 0]]
    for child, other in ((np.stack([t[:, 2], t[:, 0], m], 1), eid[e1, 2]),
                         (np.stack([t[:, 1], t[:, 2], m], 1), eid[e1, 1])):
        again = split[other]
        out.append(child[~again])
        par.append(e1[~again])
        c, m2 = child[again], mid_of[other[again]]
        out += [np.stack([c[:, 2], c[:, 0], m2], 1), np.stack([c[:, 1], c[:, 2], m2], 1)]
        par += [e1[again], e1[again]]
    return nodes, np.concatenate(out), np.concatenate(par), mid


def refine_zone(nodes, tris, inside, h_target, max_sweeps=16):

    parent = np.arange(len(tris))
    mids = []
    for _ in range(max_sweeps):
        p = nodes[tris]
        a = 0.5 * np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
                         - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
        c = p.mean(1)
        marked = inside(c) & (np.sqrt(2 * a) > (h_target(c) if callable(h_target) else h_target))
        if not marked.any():
            break
        nodes, tris, par, mid = bisect(nodes, tris, marked)
        parent = parent[par]
        mids.append(mid)
    return nodes, tris, parent, mids


def interp_nodal(values, mids):

    for mid in mids:
        values = np.concatenate([values, values[mid].mean(1)])
    return values

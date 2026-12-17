from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

MASS_PATTERN = np.array([[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]]) / 12.0


def structured_rect(nx, ny, lx=1.0, ly=1.0):

    xs, ys = np.linspace(0, lx, nx + 1), np.linspace(0, ly, ny + 1)
    X, Y = np.meshgrid(xs, ys)
    nodes = np.stack([X.ravel(), Y.ravel()], 1)
    idx = lambda i, j: j * (nx + 1) + i
    tris = []
    for j in range(ny):
        for i in range(nx):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            if (i + j) % 2 == 0:
                tris += [[a, b, c], [a, c, d]]
            else:
                tris += [[a, b, d], [b, c, d]]
    return nodes, np.asarray(tris, dtype=np.int64)


def cut_slit(nodes, tris, y0, x_tip):

    on = np.flatnonzero(np.isclose(nodes[:, 1], y0) & (nodes[:, 0] < x_tip - 1e-12))
    new = {int(i): len(nodes) + k for k, i in enumerate(on)}
    nodes = np.concatenate([nodes, nodes[on]])
    tris = tris.copy()
    above = nodes[tris].mean(1)[:, 1] > y0
    for e in np.flatnonzero(above):
        tris[e] = [new.get(int(i), int(i)) for i in tris[e]]
    return nodes, tris


def read_gmsh2(path):

    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f]
    names, nodes, node_index, tris, line_elems, i = {}, None, {}, [], {}, 0
    while i < len(lines):
        tag = lines[i]
        if tag == "$PhysicalNames":
            n = int(lines[i + 1])
            for k in range(n):
                dim, num, name = lines[i + 2 + k].split(maxsplit=2)
                names[(int(dim), int(num))] = name.strip('"')
            i += n + 3
        elif tag == "$Nodes":
            n = int(lines[i + 1])
            raw = np.array([lines[i + 2 + k].split() for k in range(n)], dtype=np.float64)
            node_index = {int(t): k for k, t in enumerate(raw[:, 0])}
            nodes = raw[:, 1:3].copy()
            i += n + 3
        elif tag == "$Elements":
            n = int(lines[i + 1])
            for k in range(n):
                p = [int(x) for x in lines[i + 2 + k].split()]
                etype, ntags = p[1], p[2]
                conn = [node_index[t] for t in p[3 + ntags:]]
                if etype == 2:
                    tris.append(conn)
                elif etype == 1:
                    line_elems.setdefault(names.get((1, p[3]), str(p[3])), []).append(conn)
            i += n + 3
        else:
            i += 1
    return nodes, np.asarray(tris, dtype=np.int64), {k: np.asarray(v) for k, v in line_elems.items()}


@dataclass
class Mesh:
    nodes: np.ndarray
    tris: np.ndarray
    device: torch.device
    t: dict = field(default_factory=dict)

    @property
    def n_nodes(self):
        return self.nodes.shape[0]

    @property
    def n_elems(self):
        return self.tris.shape[0]


def build_mesh(nodes, tris, device, dtype=torch.float64):

    x = nodes[tris]
    area = 0.5 * ((x[:, 1, 0] - x[:, 0, 0]) * (x[:, 2, 1] - x[:, 0, 1])
                  - (x[:, 2, 0] - x[:, 0, 0]) * (x[:, 1, 1] - x[:, 0, 1]))
    if np.any(area < 0):
        tris = tris.copy()
        tris[area < 0] = tris[area < 0][:, [0, 2, 1]]
        x = nodes[tris]
        area = np.abs(area)
    G = np.empty((len(tris), 3, 2))
    G[:, 0, 0], G[:, 1, 0], G[:, 2, 0] = x[:, 1, 1] - x[:, 2, 1], x[:, 2, 1] - x[:, 0, 1], x[:, 0, 1] - x[:, 1, 1]
    G[:, 0, 1], G[:, 1, 1], G[:, 2, 1] = x[:, 2, 0] - x[:, 1, 0], x[:, 0, 0] - x[:, 2, 0], x[:, 1, 0] - x[:, 0, 0]
    G /= (2.0 * area)[:, None, None]
    Ke = area[:, None, None] * np.einsum("eik,ejk->eij", G, G)
    Me = area[:, None, None] * MASS_PATTERN[None]
    pairs = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    pairs = np.concatenate([pairs, pairs[:, ::-1], np.repeat(np.arange(len(nodes))[:, None], 2, 1)])
    pairs = np.unique(pairs, axis=0)
    lumped = np.zeros(len(nodes))
    np.add.at(lumped, tris.ravel(), np.repeat(area / 3.0, 3))
    m = Mesh(nodes, tris, torch.device(device))
    T = lambda a, dt=dtype: torch.as_tensor(a, dtype=dt, device=m.device)
    m.t = {"nodes": T(nodes), "T": T(tris, torch.long), "area": T(area), "grads": T(G), "Ke": T(Ke),
           "Me": T(Me), "lumped": T(lumped), "senders": T(pairs[:, 0], torch.long),
           "receivers": T(pairs[:, 1], torch.long)}
    return m


def elem_to_node(mesh, values):

    T = mesh.t["T"]
    w = (mesh.t["area"] / 3.0 * values)[:, None].expand(-1, 3)
    out = torch.zeros(mesh.n_nodes, dtype=values.dtype, device=values.device)
    return out.index_add_(0, T.reshape(-1), w.reshape(-1)) / mesh.t["lumped"]


@dataclass
class Material:
    E: float = 210000.0
    nu: float = 0.3
    gc: float = 2.7
    l0: float = 0.015
    kappa: float = 1e-6

    @property
    def lam(self):
        return self.E * self.nu / ((1 + self.nu) * (1 - 2 * self.nu))

    @property
    def mu(self):
        return self.E / (2 * (1 + self.nu))

    @property
    def K(self):
        return self.lam + 2 * self.mu / 3


def strains(mesh, u, v):
    T, G = mesh.t["T"], mesh.t["grads"]
    ue, ve = u[T], v[T]
    exx = (ue * G[:, :, 0]).sum(1)
    eyy = (ve * G[:, :, 1]).sum(1)
    exy = 0.5 * ((ue * G[:, :, 1]).sum(1) + (ve * G[:, :, 0]).sum(1))
    return exx, eyy, exy


def psi_split(mat, exx, eyy, exy):

    tr = exx + eyy
    dev2 = (exx - tr / 3) ** 2 + (eyy - tr / 3) ** 2 + (tr / 3) ** 2 + 2 * exy ** 2
    pos = 0.5 * mat.K * torch.clamp(tr, min=0.0) ** 2 + mat.mu * dev2
    neg = 0.5 * mat.K * torch.clamp(tr, max=0.0) ** 2
    return pos, neg


def degradation(mesh, d, kappa):

    w = 1.0 - d[mesh.t["T"]]
    return (w * torch.bmm(mesh.t["Me"], w.unsqueeze(-1)).squeeze(-1)).sum(1) / mesh.t["area"] + kappa


def elastic_energy(mesh, mat, u, v, g):
    pos, neg = psi_split(mat, *strains(mesh, u, v))
    return (mesh.t["area"] * (g * pos + neg)).sum()


def damage_energy(mesh, d, H, gc, l0):

    de = d[mesh.t["T"]]
    w = 1.0 - de
    Me, Ke = mesh.t["Me"], mesh.t["Ke"]
    drive = (w * torch.bmm(Me, w.unsqueeze(-1)).squeeze(-1)).sum(1)
    grad = (de * torch.bmm(Ke, de.unsqueeze(-1)).squeeze(-1)).sum(1)
    mass = (de * torch.bmm(Me, de.unsqueeze(-1)).squeeze(-1)).sum(1)
    return (H * drive + 0.5 * gc * (l0 * grad + mass / l0)).sum()


def nodal_residual(energy_fn, *fields):

    xs = [f.detach().clone().requires_grad_(True) for f in fields]
    return torch.autograd.grad(energy_fn(*xs), xs)

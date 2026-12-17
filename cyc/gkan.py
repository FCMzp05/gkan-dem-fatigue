from __future__ import annotations

import torch
import torch.nn as nn


def cheby_basis(x, degree):
    xn = torch.tanh(x)
    ts = [torch.ones_like(xn), xn]
    for _ in range(2, degree + 1):
        ts.append(2 * xn * ts[-1] - ts[-2])
    return torch.cat(ts[: degree + 1], dim=-1)


class _SkinnyLinear(torch.autograd.Function):


    @staticmethod
    def forward(x, w, b):
        return (x.unsqueeze(-1) * w.t()).sum(1) + b

    generate_vmap_rule = True

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(inputs[0])
        ctx.save_for_forward(inputs[0], inputs[1])

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors[:1]
        return None, g.t() @ x, g.sum(0)

    @staticmethod
    def jvp(ctx, x_t, w_t, b_t):
        x, w = ctx.saved_tensors
        out = 0.0
        if w_t is not None:
            out = out + (x.unsqueeze(-1) * w_t.t()).sum(1)
        if x_t is not None:
            out = out + (x_t.unsqueeze(-1) * w.t()).sum(1)
        if b_t is not None:
            out = out + b_t
        return out


SKINNY = 0


class _FusedLinear(torch.autograd.Function):


    @staticmethod
    def forward(x, w, b, wgrad_gemm):
        y = (x.unsqueeze(-1) * w.t()).sum(1)
        return y if b is None else y + b

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(inputs[0], inputs[1])
        ctx.gemm, ctx.has_b = inputs[3], inputs[2] is not None

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        gx = (g.unsqueeze(-1) * w).sum(1) if ctx.needs_input_grad[0] else None
        gw = None
        if ctx.needs_input_grad[1]:
            gw = g.t() @ x if ctx.gemm else (g.unsqueeze(-1) * x.unsqueeze(1)).sum(0)
        gb = g.sum(0) if ctx.has_b and ctx.needs_input_grad[2] else None
        return gx, gw, gb, None


def _lin(layer, x):
    return _FusedLinear.apply(x, layer.weight, layer.bias, SKINNY == 1) if SKINNY else layer(x)


class ChebyKANLayer(nn.Module):
    def __init__(self, n_in, n_out, degree=3, gain=0.5, bias=True):
        super().__init__()
        self.degree = degree
        self.linear = nn.Linear(n_in * (degree + 1), n_out, bias=bias)
        nn.init.xavier_uniform_(self.linear.weight, gain=gain)
        if bias:
            nn.init.zeros_(self.linear.bias)

    def forward(self, x):
        return _lin(self.linear, cheby_basis(x, self.degree))


class ChebyKANMLP(nn.Module):
    def __init__(self, n_in, hidden, n_out, n_layers, degree=3, out_gain=0.5):
        super().__init__()
        sizes = [n_in] + [hidden] * n_layers + [n_out]
        self.layers = nn.ModuleList(
            ChebyKANLayer(sizes[i], sizes[i + 1], degree,
                          gain=out_gain if i == len(sizes) - 2 else 0.5)
            for i in range(len(sizes) - 1))

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = torch.tanh(layer(x))
        return self.layers[-1](x)


class MLP(nn.Module):


    def __init__(self, n_in, hidden, n_out, n_layers, degree=None, out_gain=0.5):
        super().__init__()
        sizes = [n_in] + [hidden] * n_layers + [n_out]
        self.layers = nn.ModuleList(nn.Linear(sizes[i], sizes[i + 1]) for i in range(len(sizes) - 1))
        for i, layer in enumerate(self.layers):
            nn.init.xavier_uniform_(layer.weight, gain=out_gain if i == len(self.layers) - 1 else 1.0)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = torch.tanh(layer(x))
        return self.layers[-1](x)


class Processor(nn.Module):
    def __init__(self, latent, n_edge, degree, kan=True, aggr="mean"):
        super().__init__()
        self.kan = kan
        self.degree = degree
        self.aggr = aggr
        if aggr == "attention":
            self.att = nn.Linear(latent, 1, bias=False)
            nn.init.xavier_uniform_(self.att.weight, gain=0.5)
        nb = degree + 1 if kan else 1
        self.ws = nn.Linear(latent * nb, latent, bias=False)
        self.wr = nn.Linear(latent * nb, latent, bias=False)
        self.we = nn.Linear(n_edge * nb, latent, bias=True)
        for lin in (self.ws, self.wr, self.we):
            nn.init.xavier_uniform_(lin.weight, gain=0.5)
        nn.init.zeros_(self.we.bias)
        block = ChebyKANLayer if kan else None
        if kan:
            self.msg2 = block(latent, latent, degree)
            self.node = ChebyKANMLP(latent, latent, latent, 1, degree)
        else:
            self.msg2 = nn.Linear(latent, latent)
            self.node = MLP(latent, latent, latent, 1)

    def basis(self, x):
        return cheby_basis(x, self.degree) if self.kan else x

    def forward(self, h, s, r, e, inv_deg):
        bh = self.basis(h)
        if self.kan and self.aggr == "mean":
            me = _SkinnyLinear.apply(self.basis(e), self.we.weight, self.we.bias)
            b = cheby_basis(torch.tanh(_lin(self.ws, bh)[s] + _lin(self.wr, bh)[r] + me), self.degree)
            bsum = torch.zeros(h.shape[0], b.shape[1], dtype=b.dtype, device=b.device).index_add_(0, r, b)
            return h + self.node(_lin(self.msg2.linear, bsum * inv_deg))
        m = self.ws(bh)[s] + self.wr(bh)[r] + self.we(self.basis(e))
        m = self.msg2(torch.tanh(m))
        if self.aggr == "add":
            agg = torch.zeros_like(h).index_add_(0, r, m)
        elif self.aggr == "attention":
            a = torch.exp(torch.tanh(self.att(m)))
            den = torch.zeros(h.shape[0], 1, dtype=h.dtype, device=h.device).index_add_(0, r, a)
            agg = torch.zeros_like(h).index_add_(0, r, a * m) / den.clamp_min(1e-12)
        else:
            agg = torch.zeros_like(h).index_add_(0, r, m) * inv_deg
        return h + self.node(agg)


class GKAN(nn.Module):
    def __init__(self, n_in, n_out, neurons=64, mpnn=2, hidden=1, degree=3,
                 n_edge=3, kan=True, out_gain=0.1, aggr="mean"):
        super().__init__()
        body = ChebyKANMLP if kan else MLP
        self.encoder = body(n_in, neurons, neurons, hidden, degree)
        self.processors = nn.ModuleList(Processor(neurons, n_edge, degree, kan, aggr) for _ in range(mpnn))
        self.decoder = body(neurons, neurons, n_out, hidden, degree, out_gain=out_gain)

    def forward(self, x, graph):
        h = self.encoder(x)
        for p in self.processors:
            h = p(h, graph["s"], graph["r"], graph["e"], graph["inv_deg"])
        return self.decoder(h)


def make_graph(mesh, dtype=torch.float32):
    s, r = mesh.t["senders"], mesh.t["receivers"]
    order = torch.argsort(r * mesh.n_nodes + s)
    s, r = s[order], r[order]
    x = mesh.t["nodes"]
    vec = x[r] - x[s]
    ln = torch.linalg.norm(vec, dim=1, keepdim=True)
    scale = ln[ln > 0].median()
    e = torch.cat([vec / scale, ln / scale], dim=1).to(dtype)
    deg = torch.zeros(mesh.n_nodes, device=x.device).index_add_(0, r, torch.ones_like(r, dtype=torch.float32))
    return {"s": s, "r": r, "e": e, "inv_deg": (1.0 / deg.clamp_min(1.0)).to(dtype)[:, None]}

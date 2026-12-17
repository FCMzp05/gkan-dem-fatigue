from __future__ import annotations

import math

import torch

_SIDE = {}


def _side_stream():
    dev = torch.cuda.current_device()
    if dev not in _SIDE:
        _SIDE[dev] = torch.cuda.Stream()
    return _SIDE[dev]


class GraphedLBFGS:
    def __init__(self, net, loss_fn, inputs, history=20, use_graph=True):
        self.net, self.loss_fn, self.inp = net, loss_fn, inputs
        self.params = [p for p in net.parameters() if p.requires_grad]
        flat = torch.cat([p.detach().reshape(-1) for p in self.params]).contiguous()
        self.theta = flat
        o = 0
        for p in self.params:
            n = p.numel()
            p.data = flat[o:o + n].view_as(p)
            o += n
        self.n = flat.numel()
        self.g = torch.zeros_like(flat)
        self.f = torch.zeros((), dtype=torch.float64, device=flat.device)
        self.history = history
        self.graph = None
        self.use_graph = use_graph and flat.is_cuda

    def set_inputs(self, **kw):
        for k, v in kw.items():
            t = self.inp[k]
            if torch.is_tensor(v):
                t.copy_(v)
            else:
                t.fill_(v)

    def _eval_body(self):
        loss = self.loss_fn(self.inp)
        grads = torch.autograd.grad(loss, self.params)
        self.g.copy_(torch.cat([gr.reshape(-1) for gr in grads]))
        self.f.copy_(loss.detach())

    def _capture(self):
        s = _side_stream()
        s.wait_stream(torch.cuda.current_stream())
        keep = self.theta.clone()
        with torch.cuda.stream(s):
            for _ in range(3):
                self._eval_body()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._eval_body()
        self.theta.copy_(keep)

    def evaluate(self):
        if self.use_graph:
            if self.graph is None:
                self._capture()
            self.graph.replay()
        else:
            self._eval_body()

    def reset_memory(self):
        self.mem = None

    def run(self, max_iter, rel_tol=1e-10, c1=1e-4, max_backtrack=30,
            keep_history=False, check=None, check_every=25, check_first=False):

        if check is not None and check_first and check():
            return 0, 0, float("nan")
        self.evaluate()
        f = float(self.f)
        g = self.g.clone()
        mem = getattr(self, "mem", None) if keep_history else None
        S, Y = (list(mem[0]), list(mem[1])) if mem else ([], [])
        RHO = [None] * len(S)
        n_eval, it = 1, 0
        d = -self._apply_inverse_hessian(g, S, Y)
        if S and float((g * d).sum()) >= 0.0:
            S, Y, RHO = [], [], []
            d = -g
        theta0 = torch.empty_like(self.theta)
        stall = 0
        for it in range(1, max_iter + 1):
            if it == 1 and not S:
                t = min(1.0, 1.0 / max(float(g.abs().sum()), 1e-30))
            else:
                t = 1.0
            gtd = (g * d).sum()
            theta0.copy_(self.theta)
            accepted = False
            for _ in range(max_backtrack):
                self.theta.copy_(theta0).add_(d, alpha=t)
                self.evaluate()
                n_eval += 1
                fn, slope = torch.stack([self.f, gtd.to(self.f.dtype)]).tolist()
                if math.isfinite(fn) and fn <= f + c1 * t * slope:
                    accepted = True
                    break
                t *= 0.5 if not math.isfinite(fn) else max(0.1, min(0.5, -0.5 * slope * t / (fn - f - slope * t + 1e-300)))
            if not accepted:
                self.theta.copy_(theta0)
                self.evaluate()
                n_eval += 1
                S, Y = [], []
                break
            s = d * t
            y = self.g - g
            ys = (y * s).sum()
            if float(ys) > 1e-12 * float((y * y).sum()):
                if len(S) == self.history:
                    S.pop(0), Y.pop(0), RHO.pop(0)
                S.append(s)
                Y.append(y)
                RHO.append(1.0 / ys)
            g = self.g.clone()
            df = f - fn
            f = fn
            if df <= rel_tol * max(abs(f), 1e-30):
                stall += 1
                if stall >= 3:
                    break
            else:
                stall = 0
            if check is not None and it % check_every == 0 and check():
                break
            d = -self._apply_inverse_hessian(g, S, Y)
        if keep_history:
            self.mem = (S, Y)
        return it, n_eval, f

    @staticmethod
    def _apply_inverse_hessian(g, S, Y):

        if not S:
            return g.clone()
        Sm = torch.stack(S)
        Ym = torch.stack(Y)
        SY = Sm @ Ym.T
        gamma = SY[-1, -1] / (Ym[-1] @ Ym[-1])
        R = torch.triu(SY)
        Dg = torch.diagonal(SY)
        p1 = Sm @ g
        p2 = gamma * (Ym @ g)
        a = torch.linalg.solve_triangular(R, p1[:, None], upper=True)[:, 0]
        w = Dg * a + gamma * (Ym @ (Ym.T @ a)) - p2
        top = torch.linalg.solve_triangular(R.T, w[:, None], upper=False)[:, 0]
        return gamma * g + Sm.T @ top - gamma * (Ym.T @ a)


class FusedLBFGS(GraphedLBFGS):


    def __init__(self, net, loss_fn, inputs, history=20, use_graph=True):
        super().__init__(net, loss_fn, inputs, history, use_graph)
        m, n, dev = history, self.n, self.theta.device
        z = lambda *s: torch.zeros(*s, dtype=self.theta.dtype, device=dev)
        self.Sb, self.Yb, self.mask = z(m, n), z(m, n), z(m)
        self.k = 0
        self.g_old, self.dvec, self.theta0 = z(n), z(n), z(n)
        self.t_dev = z(())
        self.gtd = z(())
        self.packed = torch.zeros(4, dtype=torch.float64, device=dev)
        self.g_dir = self.g_trial = self.g_push = None

    def reset_memory(self):
        self.Sb.zero_()
        self.Yb.zero_()
        self.mask.zero_()
        self.k = 0

    def _dir_body(self):
        S, Y, g = self.Sb, self.Yb, self.g_old
        if S.dtype == torch.float32:
            SY = (S @ Y.T).double()
            yy_last = (Y[-1] @ Y[-1]).double()
            gamma = SY[-1, -1] / yy_last
            R = torch.triu(SY) + torch.diag(1.0 - self.mask.double())
            p1 = (S @ g).double()
            p2 = gamma * (Y @ g).double()
            a = torch.linalg.solve_triangular(R, p1[:, None], upper=True)[:, 0]
            YY = (Y @ Y.T).double()
            w = torch.diagonal(SY) * a + gamma * (YY @ a) - p2
            top = torch.linalg.solve_triangular(R.T, w[:, None], upper=False)[:, 0]
            gamma32 = gamma.to(g.dtype)
            self.dvec.copy_(-(gamma32 * g + S.T @ top.to(g.dtype) - gamma32 * (Y.T @ a.to(g.dtype))))
            self.gtd.copy_((g * self.dvec).sum())
            return
        SY = S @ Y.T
        gamma = SY[-1, -1] / (Y[-1] @ Y[-1])
        R = torch.triu(SY) + torch.diag(1.0 - self.mask)
        p1 = S @ g
        p2 = gamma * (Y @ g)
        a = torch.linalg.solve_triangular(R, p1[:, None], upper=True)[:, 0]
        w = torch.diagonal(SY) * a + gamma * (Y @ (Y.T @ a)) - p2
        top = torch.linalg.solve_triangular(R.T, w[:, None], upper=False)[:, 0]
        self.dvec.copy_(-(gamma * g + S.T @ top - gamma * (Y.T @ a)))
        self.gtd.copy_((g * self.dvec).sum())

    def _trial_body(self):
        self.theta.copy_(self.theta0).add_(self.dvec * self.t_dev)
        self._eval_body()
        y = self.g - self.g_old
        self.packed.copy_(torch.stack([self.f, self.gtd.double(), (self.dvec * y).sum().double(),
                                       (y * y).sum().double()]))

    def _push_body(self):
        s = self.dvec * self.t_dev
        y = self.g - self.g_old
        self.Sb.copy_(torch.roll(self.Sb, -1, 0))
        self.Yb.copy_(torch.roll(self.Yb, -1, 0))
        self.mask.copy_(torch.roll(self.mask, -1, 0))
        self.Sb[-1].copy_(s)
        self.Yb[-1].copy_(y)
        self.mask[-1:].fill_(1.0)

    def _graphs(self):
        if self.graph is None:
            self._capture()
        pool = self.graph.pool()
        keep = [x.clone() for x in (self.theta, self.g, self.f, self.Sb, self.Yb, self.mask, self.g_old,
                                    self.dvec, self.theta0)]
        self.theta0.copy_(self.theta)
        out = []
        for body in (self._dir_body, self._trial_body, self._push_body):
            s = _side_stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    body()
            torch.cuda.current_stream().wait_stream(s)
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr, pool=pool):
                body()
            out.append(gr)
        for x, v in zip((self.theta, self.g, self.f, self.Sb, self.Yb, self.mask, self.g_old,
                         self.dvec, self.theta0), keep):
            x.copy_(v)
        self.g_dir, self.g_trial, self.g_push = out

    def _direction(self):
        if self.k == 0:
            self.dvec.copy_(-self.g_old)
            self.gtd.copy_((self.g_old * self.dvec).sum())
        else:
            self.g_dir.replay()

    def run(self, max_iter, rel_tol=1e-10, c1=1e-4, max_backtrack=30,
            keep_history=False, check=None, check_every=25, check_first=False):
        if not self.use_graph:
            return super().run(max_iter, rel_tol, c1, max_backtrack, keep_history, check,
                               check_every, check_first)
        if check is not None and check_first and check():
            return 0, 0, float("nan")
        if self.g_dir is None:
            self._graphs()
        saved = None if keep_history else (self.Sb.clone(), self.Yb.clone(), self.mask.clone(), self.k)
        if not keep_history:
            self.reset_memory()
        self.evaluate()
        self.g_old.copy_(self.g)
        self._direction()
        f, gtd = (float(x) for x in torch.stack([self.f, self.gtd.double()]).tolist())
        if self.k and gtd >= 0.0:
            self.reset_memory()
            self._direction()
            gtd = float(self.gtd)
        n_eval, it = 1, 0
        stall = 0
        for it in range(1, max_iter + 1):
            t = min(1.0, 1.0 / max(float(self.g_old.abs().sum()), 1e-30)) if it == 1 and not self.k else 1.0
            self.theta0.copy_(self.theta)
            accepted = False
            for _ in range(max_backtrack):
                self.t_dev.fill_(t)
                self.g_trial.replay()
                n_eval += 1
                fn, slope, dy, yy = self.packed.tolist()
                if math.isfinite(fn) and fn <= f + c1 * t * slope:
                    accepted = True
                    break
                t *= 0.5 if not math.isfinite(fn) else max(0.1, min(0.5, -0.5 * slope * t / (fn - f - slope * t + 1e-300)))
            if not accepted:
                self.theta.copy_(self.theta0)
                self.evaluate()
                n_eval += 1
                self.reset_memory()
                break
            ys = t * dy
            if ys > 1e-12 * yy:
                self.g_push.replay()
                self.k = min(self.k + 1, self.history)
            self.g_old.copy_(self.g)
            df = f - fn
            f = fn
            if df <= rel_tol * max(abs(f), 1e-30):
                stall += 1
                if stall >= 3:
                    break
            else:
                stall = 0
            if check is not None and it % check_every == 0 and check():
                break
            self._direction()
        if saved is not None:
            self.Sb.copy_(saved[0])
            self.Yb.copy_(saved[1])
            self.mask.copy_(saved[2])
            self.k = saved[3]
        return it, n_eval, f

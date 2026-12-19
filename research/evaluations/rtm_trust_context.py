"""R1398. Cache the eight causal trust prompts at Qwen's last MLP."""

import rtm_trust_local_fit as fit
import torch
from torch.nn import functional as F

SCALE = 4.0


def prompt(i):
    assert i in range(8)
    sign = "at least half" if i & 4 else "below half"
    level = "high" if i & 2 else "low"
    change = "decreased" if i & 1 else "not decreased"
    return (
        f"The estimated probability that the record belongs here is {sign}. "
        f"The distance from an even chance is {level}. "
        f"Over the last four requests this probability has {change}. " + fit.qwen.PROMPT
    )


def states(odds):
    assert odds.ndim == 2 and odds.shape[1] == 64 and odds.isfinite().all()
    q = odds.double().sigmoid()
    lag = F.pad(q[:, :-4], (4, 0), value=0.5)
    return (
        (q >= 0.5).long() * 4 + ((q - 0.5).abs() >= 0.25).long() * 2 + (q < lag).long()
    )


def inputs(part):
    x, s = fit.make(part)
    context = states(
        torch.tensor(part["odds"], dtype=torch.float64).reshape(-1, 64)
    ).ravel()
    return torch.cat([x, context[:, None]], 1), s


def linear(x, w):
    return (x[:, :8] @ w).gather(1, x[:, 8:9].long()).squeeze(1)


def basis(g):
    assert g.ndim == 2 and g.shape[0] == 8
    u = torch.linalg.pinv(g.double()).T.float()
    gap = float((g.double() @ u.double().T - torch.eye(8)).abs().max())
    assert gap < 1e-5
    return u, gap


class Context:
    def __init__(self, net):
        self.net = net
        residuals, hidden = [], []

        def cache(_layer, x, y):
            residuals.append(x[0][:, -1].detach().clone())
            hidden.append(y[:, -1].detach().clone())

        with net.layer.post_attention_layernorm.register_forward_hook(cache):
            self.full_base = torch.cat([self.full(i) for i in range(8)])
        self.h = torch.cat(hidden)
        self.r = torch.cat(residuals)
        assert self.r.shape == self.h.shape == (8, 1024)
        self.tokens = [len(net.tokenizer(prompt(i)).input_ids) for i in range(8)]
        self.table = {}
        for swap in (False, True):
            x = self.h.clone().requires_grad_()
            y = self.tail(x, self.r, swap)
            g = torch.autograd.grad(y.sum(), x)[0]
            u, gap = basis(g)
            self.table[swap] = (u, g, gap)
        self.baseline = float(
            (self.full_base - self.tail(self.h, self.r, False)).abs().max()
        )
        assert self.baseline <= 1e-4

    def tail(self, x, r, swap):
        m = self.net.mlp
        if swap:
            gate = F.linear(x, self.net.shifted)
            v = m.down_proj(m.act_fn(gate) * m.up_proj(x))
        else:
            v = m(x)
        scores = self.net.norm(r + v) @ self.net.head.T
        return scores[:, 1] - scores[:, 0]

    def read(self, x, w, swap=False, reverse=False):
        i = x[:, 8].long()
        if reverse:
            i = 7 - i
        h, r = self.h[i], self.r[i]
        shift = (SCALE * (x[:, :8] @ w)) @ self.table[swap][0]
        ref = self.tail(h, r, swap)
        return (self.tail(h + shift, r, swap) - ref) / SCALE

    @torch.no_grad()
    def full(self, i, delta=None):
        def inject(_layer, args):
            z = args[0].clone()
            z[:, -1] += delta
            return (z,)

        if delta is None:
            y = self.net.logits(prompt(i))
        else:
            with self.net.mlp.register_forward_pre_hook(inject):
                y = self.net.logits(prompt(i))
        return y[:, 9542] - y[:, 874]

    @torch.no_grad()
    def check(self, x, s, w, p):
        cases = []
        for i in range(8):
            ids = torch.where(x[:, 8] == i)[0]
            if not ids.numel():
                continue
            for j in (ids[0], ids[x[ids, 5].argmax()]):
                z = x[j : j + 1]
                delta = (SCALE * (z[:, :8] @ w)) @ self.table[False][0]
                a = (self.full(i, delta) - self.full_base[i]) / SCALE
                b = fit.predict(z, s[j : j + 1], a)
                cases.append(
                    {
                        "state": i,
                        "id": int(j),
                        "full": float(b.item()),
                        "error": float(abs(b.item() - p[j])),
                    }
                )
        return cases

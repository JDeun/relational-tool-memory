"""R1668. Four named state logits from two last-query attention score writes."""

import sys
from pathlib import Path
from unittest.mock import patch

import rtm_age_panel_seal as seal
import rtm_trust_shift_attention as attention
import torch

b = seal.b
PROMPT = (
    "Given a past experience and a current relation, classify the tool state as "
    "stable, changed, faulty or restored. State:"
)
WORDS = (" stable", " changed", " faulty", " restored")
IDS = [14733, 5324, 55639, 26137]
KINDS = ("internal", "rotate", "permuted", "tangent", "direct")


def center(x):
    return x - x.mean(-1, keepdim=True)


def write(x, w):
    a, c = (2 * x).chunk(2, dim=-1)
    return torch.stack([a @ w[0], (c - a) @ w[1]], -1)


def revise(x, score):
    current = 2 * x[..., 8:].reshape(-1, 4, 2)
    tilted = current * (0.8 * score.tanh()).exp().unsqueeze(-1)
    return tilted / tilted.sum((1, 2), keepdim=True)


def direct(z):
    out = z[..., 1] * (1 + z[..., 0].tanh())
    return center(out[:, ::2] - out[:, 1::2])


class Reader:
    def __init__(self, path):
        # Capture the prefix once. Only the last-query attention logits change.
        with patch.object(attention, "PROMPT", PROMPT):
            self.base = attention.Attention(path)
        net = self.base.net
        assert [
            net.tokenizer(w, add_special_tokens=False).input_ids for w in WORDS
        ] == [[i] for i in IDS]
        self.head = net.model.lm_head.weight[IDS].detach().double()
        self.jac = {}
        self.scale = {}
        for swap in (False, True):
            coef = torch.zeros((1, 8, 2), dtype=torch.float64, requires_grad=True)
            y = center(self.tail(coef, swap))
            grad = torch.stack(
                [torch.autograd.grad(v, coef, retain_graph=True)[0][0] for v in y[0]]
            )
            self.jac[swap] = grad
            norms = (4 * self.base.mass[..., 1] * grad[..., 1]).square().sum(-1)
            self.scale[swap] = max(0.01, float(norms.mean().sqrt()))

    def tail(self, coef, swap=False):
        a = self.base
        block = a.last.block
        residual = a.r + coef.flatten(1) @ a.dictionary
        hidden = block.post_attention_layernorm(residual)
        if swap:
            mlp = block.mlp
            gate = torch.nn.functional.linear(hidden, a.shifted)
            result = mlp.down_proj(mlp.act_fn(gate) * mlp.up_proj(hidden))
        else:
            result = block.mlp(hidden)
        return a.norm(residual + result) @ self.head.T

    def score(self, z, kind):
        assert kind in KINDS
        if kind == "direct":
            return direct(z)
        swap = kind == "permuted"
        n = len(z)
        off = z * z.new_tensor([1, 0])
        coeff = attention.coefficients(torch.cat([z, off]), self.base.mass)
        if kind == "tangent":
            y = coeff.flatten(1) @ self.jac[False].flatten(1).T
        else:
            y = self.tail(coeff, swap)
        delta = center(y[:n] - y[n:]) / self.scale[swap]
        return delta.roll(1, -1) if kind == "rotate" else delta

    @torch.no_grad()
    def full(self, z):
        a = self.base

        def inject(_m, args, kw):
            hidden = kw["hidden_states"]
            n, t, _ = hidden.shape
            mask = kw["attention_mask"]
            if mask is None:
                mask = hidden.new_zeros(n, 8, t, t)
                mask.masked_fill_(
                    torch.ones(t, t, dtype=torch.bool).triu(1), float("-inf")
                )
            else:
                mask = mask.expand(n, 8, t, t).clone()
            mask[:, :, -1, attention.POSITIONS] += 4 * z.tanh()
            return args, {**kw, "attention_mask": mask}

        with (
            a.attn.register_forward_pre_hook(inject, with_kwargs=True),
            patch.object(a.net, "head", self.head),
        ):
            return attention.precision.forward(a.net, a.last, a.norm, PROMPT, len(z))

    @torch.no_grad()
    def check(self, x, w):
        z = write(x, w)
        packed = torch.cat([z, z * z.new_tensor([1, 0])])
        raw = self.full(packed)
        cached = self.tail(attention.coefficients(packed, self.base.mass))
        full = center(raw[: len(x)] - raw[len(x) :]) / self.scale[False]
        result = revise(x, self.score(z, "internal"))
        off = revise(x, self.score(z * z.new_tensor([1, 0]), "internal"))
        empty = revise(x, self.score(write(x, torch.zeros_like(w)), "internal"))
        baseline = 2 * x[:, 8:].reshape(-1, 4, 2)
        restored = revise(x, self.score(write(x, w), "internal"))
        check = {
            "logits": float((raw - cached).abs().max()),
            "forecast": float((revise(x, full) - result).abs().max()),
            "remove": float((baseline - off).abs().max()),
            "zero": float((baseline - empty).abs().max()),
            "restore": float((restored - result).abs().max()),
        }
        assert max(check["logits"], check["forecast"]) <= 1e-8
        assert max(check[k] for k in ("zero", "remove", "restore")) <= 1e-10
        return check


def training():
    doc = b.fresh.read(seal.fixed.direct.data.PATH)
    assert seal.digest(doc) == seal.fixed.direct.SOURCE
    x = torch.tensor(doc["train"]["x"], dtype=torch.float64).reshape(-1, 16)
    y = torch.tensor(doc["train"]["y"], dtype=torch.float64).ravel()
    order = torch.tensor(doc["order"], dtype=torch.long)
    assert len(x) == len(y) == 8192 and order.shape == (512, 32)
    for epoch in order.reshape(2, -1):
        assert torch.equal(epoch.sort().values, torch.arange(len(x)))
    return x, y, order


def probe(path):
    x, _, _ = training()
    net = Reader(path)
    before = net.base.net.ordinary()
    w = (
        torch.randn(
            (2, 8, 8),
            generator=torch.Generator().manual_seed(166801),
            dtype=torch.float64,
        )
        * 0.3
    )
    checks = net.check(x[::511][:16], w)
    after = net.base.net.ordinary()
    assert before.shape == (6, 248320) and torch.equal(before, after)
    z = write(x[1:33], w)
    step = 1e-5
    err = float(
        (net.score(z * step, "internal") - net.score(z * step, "tangent")).abs().max()
        / step
    )
    assert err < 1e-4
    return {
        "run": 1668,
        "model": attention.qwen.checkpoint.MODEL,
        "revision": attention.qwen.checkpoint.REVISION,
        "words": list(WORDS),
        "ids": IDS,
        "checks": checks,
        "scale": [net.scale[False], net.scale[True]],
        "derivativeError": err,
        "ordinary": {
            "count": len(before),
            "logits": before.size(-1),
            "max": float((after - before).abs().max()),
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    b.decoder.print_report(probe(Path(sys.argv[1])))

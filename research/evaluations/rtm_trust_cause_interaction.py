"""R1672. Isolate the joint response of experience and relation writes."""

import sys
from pathlib import Path

import rtm_trust_cause_attention as base
import torch

KINDS = ("internal", "rotate", "permuted", "mixed", "direct")


def corners(z):
    return torch.cat(
        [z, z * z.new_tensor([1, 0]), z * z.new_tensor([0, 1]), torch.zeros_like(z)]
    )


def joint(y):
    a, b, c, d = y.chunk(4)
    return base.center((a - b) - (c - d))


def quadratic(z, h):
    return torch.einsum("bi,kij,bj->bk", z[..., 0], h, z[..., 1])


def mixed_jacobian(fn):
    z = torch.zeros((1, 8, 2), dtype=torch.float64, requires_grad=True)
    y = base.center(fn(z))[0]
    blocks = []
    for a in y:
        g = torch.autograd.grad(a, z, create_graph=True, retain_graph=True)[0][0, :, 0]
        blocks.append(
            torch.stack(
                [torch.autograd.grad(t, z, retain_graph=True)[0][0, :, 1] for t in g]
            )
        )
    out = torch.stack(blocks).detach()
    assert out.shape == (4, 8, 8) and out.isfinite().all()
    scale = max(0.000001, float(out.square().sum((1, 2)).mean().sqrt()))
    return out, scale


class Reader(base.Reader):
    revise = staticmethod(base.revise)

    def __init__(self, path):
        super().__init__(path)
        self.h = {}
        for swap in (False, True):
            self.h[swap], self.scale[swap] = mixed_jacobian(
                lambda z, swap=swap: self.logits(z, swap)
            )

    def logits(self, z, swap=False):
        return self.tail(base.attention.coefficients(z, self.base.mass), swap)

    def score(self, z, kind):
        assert kind in KINDS
        if kind == "direct":
            a = z[..., 0] * z[..., 1]
            return base.center(a[:, ::2] - a[:, 1::2])
        if kind == "mixed":
            return quadratic(z, self.h[False]) / self.scale[False]
        swap = kind == "permuted"
        v = joint(self.logits(corners(z), swap)) / self.scale[swap]
        return v.roll(1, -1) if kind == "rotate" else v

    @torch.no_grad()
    def check(self, x, w):
        z = base.write(x, w)
        raw = self.full(corners(z))
        cached = self.logits(corners(z))
        score = self.score(z, "internal")
        y = self.revise(x, score)
        target = 2 * x[:, 8:].reshape(-1, 4, 2)
        result = {
            "logits": float((raw - cached).abs().max()),
            "forecast": float(
                (self.revise(x, joint(raw) / self.scale[False]) - y).abs().max()
            ),
        }
        for key, flag in (("episode", [0, 1]), ("relation", [1, 0]), ("zero", [0, 0])):
            p = self.revise(x, self.score(z * z.new_tensor(flag), "internal"))
            result[key] = float(abs(p - target).max())
            assert result[key] <= 1e-10
        result["restore"] = float(
            (self.revise(x, self.score(base.write(x, w), "internal")) - y).abs().max()
        )
        assert result["restore"] <= 1e-10 and max(result.values()) <= 1e-8
        return result


def initial():
    w = torch.zeros((2, 8, 8), dtype=torch.float64)
    w[0] = (
        torch.randn(
            (8, 8), generator=torch.Generator().manual_seed(167301), dtype=w.dtype
        )
        * 0.1
    )
    return w


def probe(path):
    x, _, _ = base.training()
    net = Reader(path)
    before = net.base.net.ordinary()
    rng = torch.Generator().manual_seed(167201)
    w = torch.randn((2, 8, 8), generator=rng, dtype=torch.float64) * 0.3
    checks = net.check(x[::511][:16], w)
    after = net.base.net.ordinary()
    assert before.shape == (6, 248320) and torch.equal(before, after)
    z = torch.randn((6, 8, 2), generator=rng, dtype=w.dtype) * 0.25
    step = 0.001
    t = z * step
    u = t * t.new_tensor([1, -1])
    estimate = base.center(
        net.logits(t) - net.logits(u) - net.logits(-u) + net.logits(-t)
    ) / (4 * step**2)
    err = float((estimate - quadratic(z, net.h[False])).abs().max())
    assert err < 1e-6, err
    return {
        "run": 1672,
        "model": base.attention.qwen.checkpoint.MODEL,
        "revision": base.attention.qwen.checkpoint.REVISION,
        "words": list(base.WORDS),
        "ids": base.IDS,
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
    base.b.decoder.print_report(probe(Path(sys.argv[1])))

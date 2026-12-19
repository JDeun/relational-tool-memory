"""R5522. Learn a signed shift inside the direct reference's Brier interval."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_bounded_fallback as previous
import rtm_carry_online_budget_confirmation_fallback as g
import torch

from research.runtime.rtm_duration_interval import DurationInterval

r = g.r
REG = "48fd68b79771ef53b1552e8348a56952fc9c3b54"
LOCK = "97b9a3bccc3d801e6eba3848a8d482e9c254acafd2b807c7ce91c449aedb335d"
DEST = r.source.ROOT / "rtm-autoresearch-5522-confirmation-directional.json"
NAMES = (*r.NAMES, "reference", "nearest", "far", "anchor", "first")


class Correction:
    def __init__(self, reference, anchor, u, v):
        self.shape = reference.shape
        if self.shape != anchor.shape:
            raise ValueError("Mismatched predictions")
        y = np.broadcast_arrays(reference, u, v)
        self.band = DurationInterval(
            reference.flatten(), np.stack([x.flatten() for x in y[1:]])
        )
        self.c = reference
        self.m = self.band.minimax.reshape(self.shape)
        self.h = self.m - reference
        self.other = np.where(
            self.h >= 0,
            self.band.right.reshape(self.shape),
            self.band.left.reshape(self.shape),
        )
        self.a = anchor
        np.testing.assert_allclose(
            self.band.minimum_gain(self.m.ravel()),
            self.h.ravel() ** 2,
            rtol=0,
            atol=1e-14,
        )
        self.check(anchor)
        self.check(self.other)

    def check(self, x):
        value = self.band.minimum_gain(x.ravel())
        if (value < -1e-14).any() or (value > self.h.ravel() ** 2 + 1e-14).any():
            raise ValueError("Inconsistent gain in the admissible interval")

    def apply(self, amount):
        if amount.shape != self.shape or not np.isfinite(amount).all():
            raise ValueError("Invalid shift")
        prop = np.clip(self.a + self.h * amount, 0, 1)
        x = self.band.project(prop.ravel()).reshape(self.shape)
        self.check(x)
        return x


def movements(weight, ctx, x):
    change = np.abs(x - ctx.c) - np.abs(ctx.a - ctx.c)
    return np.array(
        [
            weight.sum(),
            weight[ctx.h != 0].sum(),
            weight[change > 1e-12].sum(),
            weight[change < -1e-12].sum(),
            weight[np.abs(change) <= 1e-12].sum(),
        ]
    )


class Study(g.Study):
    def __init__(self, *args):
        super().__init__(*args)
        self.out = np.zeros((*self.out.shape[:-1], len(NAMES)))
        self.counts = np.zeros((7, 5))

    def action(self, at, first, q, direct, bd, u, v):
        ctx = Correction(g.reference(q, direct, bd), at.numpy(), u, v)
        return torch.from_numpy(ctx.h), ctx

    def predictions(self, coeff, choices, at, first, w, cur, context):
        ctx = context
        forecasts = []
        for n, design in enumerate(choices):
            forecasts.append(ctx.apply((design @ coeff[n]).numpy()))
        assert n == 5 and not design[..., 58:].any()
        forecasts.append(ctx.apply((design @ coeff[0]).numpy()))
        for j, x in enumerate(forecasts):
            self.counts[j] += movements(w.sum(0), ctx, x)
        return np.stack(
            [
                *forecasts,
                ctx.c,
                ctx.m,
                ctx.other,
                ctx.a,
                np.broadcast_to(first.numpy(), ctx.shape),
            ]
        )

    def finish(self, labs, ref):
        result = super().finish(labs, ref)
        for name in ("blocks", "guards"):
            refc = np.asarray(ref[name])[..., 5, 1]
            actual = np.asarray(result[name])[..., 7]
            err = float(abs(actual - refc).max())
            assert err < 1e-12
            result["errors"][name + "Reference"] = err
        np.testing.assert_allclose(
            self.counts[:, 2:].sum(1), self.counts[:, 0], rtol=1e-12, atol=0
        )
        return result


def report(root):
    assert r.source.sha(previous.DEST) == LOCK
    old = json.loads(previous.DEST.read_text())
    assert old["names"][0] == "hidden" and old["policies"][0] == "both"
    results, beta, ref = g.evaluate(root, Study)
    for key, v in results.items():
        v["previous"] = old[key]["means"][0][0]
        v["pass"] = v["pass"] and v["means"][0] > v["previous"]
    return {
        "run": 5522,
        "registration": REG,
        "source": g.LOCK,
        "direct": g.DIRECT,
        "previous": LOCK,
        "names": NAMES,
        "axes": {
            "blocks": "panel environment schedule error family name",
            "guards": "environment schedule error window name",
            "beta": "excludedPanel view feature",
            "counts": "view [total movable stronger weaker unchanged]",
        },
        "beta": beta.tolist(),
        "betaTransfer": beta.mean(0).tolist(),
        "views": r.VIEWS,
        "windows": ref["windows"],
        "pass": all(e["pass"] for e in results.values()),
        **results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    torch.set_num_threads(1)
    result = report(parser.parse_args().root)
    r.pool.prev.cache.write(DEST, result)
    print(result["pass"])

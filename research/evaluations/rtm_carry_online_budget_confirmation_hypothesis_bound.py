"""R5590. Hindsight-only bounds with four separate hypotheses and two fixed writes."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_write_trust as s
import torch

source = s.s.source
score = s.m.score
REG = "6cd21ed5ebdc6c1dffacb90e9a605c8336cc98d2"
PRIOR = "ac808eb2577ef4ec0636b1739ffe8a550371717ee1d16d0f421bf57ab062c965"
LOCK = "9c62a0382ecc5c800c15d12f15721e1639b1870eb06e7e05f148ee09007000ac"
REFERENCE = "bef764ef4f94d5da77ec5f2dea8ffead9a0311f97b9163913ec6805d57f40944"
DEST = source.ROOT / "rtm-autoresearch-5590-confirmation-hypothesis-bound.json"
ACTIONS = ("anchor", "first", "longOld", "longFlat", "shortOld", "shortFlat")
SLOTS = [score.NAMES.index(k) for k in (*ACTIONS[2:], "allFour")]
NAMES = ("mixed", "single", "twoWrites", *ACTIONS[2:], "allFour", "anchor", "first")


def alternatives(data, values, t, d):
    h, b, k = d["index"]
    flat, log, duration = data
    old = values[:, 1, t][:, h, b, k]
    span = duration[1, t][h, b, k]
    np.testing.assert_allclose(span, d["log"], atol=1e-10, rtol=0)
    return score.alternatives(
        old, flat[:, 1, t][:, h, b, k], log[:, :, t][:, :, h, b, k], span
    )[SLOTS]


def groups(new, i, d, steps):
    load = s.r.pool.fixed.transfer.read if new else source.read
    with load(f"{5233 + i}-replication-inputs") as f:
        np.testing.assert_array_equal(steps, f["steps"])
        flips = f["flips"]
    return s.timing.partitions(steps, flips, *d["index"])[1][1]


def actions(a, p, other):
    x = np.stack(np.broadcast_arrays(a, p, *other[:4]), axis=-1)
    if x.shape != (*a.shape, 6) or not ((x >= -1e-12) & (x <= 1 + 1e-12)).all():
        raise ValueError("Expected six aligned forecasts")
    return x


def moments(x, y, w, ids):
    if (
        x.ndim != 3
        or w.shape != x.shape[:2]
        or ids.shape != x.shape[1:2]
        or y.shape != ids.shape
        or not (w >= 0).all()
    ):
        raise ValueError("Misaligned groups")
    n = ids.max() + 1
    j = (ids + np.arange(len(x))[:, None] * n).ravel()
    length = n * len(x)
    d = x - x[..., :1]

    def collect(z):
        return np.bincount(j, weights=z.ravel(), minlength=length)

    k = x.shape[-1]
    gram = np.zeros((length, k, k))
    rhs = np.zeros((length, k))
    residual = y - x[..., 0]
    for r in range(1, k):
        wt = w * d[..., r]
        rhs[:, r] = collect(wt * residual)
        for c in range(1, r + 1):
            gram[:, r, c] = gram[:, c, r] = collect(wt * d[..., c])
    return gram, rhs


def product(g, r):
    return np.einsum("nij,nj->ni", g, r)


def dot(a, b):
    return np.einsum("ni,ni->n", a, b)


def optimize(g, b, limit=256):
    if (
        b.ndim != 2
        or b.shape[1] != 6
        or g.shape != (*b.shape, 6)
        or g[:, 0].any()
        or b[:, 0].any()
        or not (np.isfinite(g).all() and np.isfinite(b).all())
    ):
        raise ValueError("Invalid anchor or sufficient statistics")
    single = 2 * b - np.diagonal(g, axis1=1, axis2=2)
    best = np.eye(6)[single.argmax(1)]
    rate = s.timing.best_rate(g[:, 1, 1], b[:, 1])
    dual = np.stack((1 - rate, rate, *[np.zeros_like(rate)] * 4), axis=1)
    initial = np.where(
        (2 * rate * b[:, 1] - rate**2 * g[:, 1, 1] > single.max(1))[:, None], dual, best
    )
    r = initial.copy()
    active = np.arange(len(r))
    for _ in range(limit):
        if not len(active):
            break
        x = r[active]
        grad = 2 * (b[active] - product(g[active], x))
        more = grad.argmax(1)
        less = np.where(x > 0, grad, np.inf).argmin(1)
        gap = grad.max(1) - dot(x, grad)
        keep = gap > 1e-13
        idx = np.flatnonzero(keep)
        active = active[keep]
        if not len(active):
            break
        u, v = more[keep], less[keep]
        slope = grad[idx, u] - grad[idx, v]
        denom = 2 * (g[active, u, u] + g[active, v, v] - 2 * g[active, u, v])
        available = r[active, v]
        step = np.minimum(
            available, np.divide(slope, denom, out=available.copy(), where=denom > 0)
        )
        assert (step >= 0).all()
        r[active, u] += step
        r[active, v] -= step
    assert (r >= 0).all()
    np.testing.assert_allclose(r.sum(1), 1, atol=1e-12, rtol=0)
    gr = product(g, r)
    lower = dot(r, 2 * b - gr)
    grad = 2 * (b - gr)
    gap = np.maximum(grad.max(1) - dot(r, grad), 0.0)
    assert (lower >= dot(initial, 2 * b - product(g, initial)) - 1e-12).all()
    return r, best, lower, gap


def combine(x, weights, ids):
    assigned = weights.reshape(len(x), -1, 6)[:, ids]
    return np.einsum("rnk,rnk->rn", x, assigned), assigned


class Study(s.Study):
    def __init__(self, *args):
        super().__init__(*args)
        self.out = np.zeros((*self.out.shape[:-1], len(NAMES)))
        self.gap = np.zeros((4, 256))
        self.hist = np.zeros((4, 256, len(NAMES)))
        self.usage = np.zeros((2, 6))

    def __call__(self, i, t, d, lab, streams, heads, values):
        if self.beta is not None:
            if not t:
                self.data = score.read(i + 4 * self.new)
            self.other = alternatives(self.data, values, t, d)
            self.ids = groups(self.new, i, d, self.z[f"steps{i}"])
        super().__call__(i, t, d, lab, streams, heads, values)

    def score(self, i, t, full, rates, h, refresh, p, y, u, v, w, sel):
        a = full[-2]
        x = actions(a, p, self.other)
        ids = self.ids
        gram, rhs = moments(x, y, w.sum(0), ids)
        r, best, lower, gap = optimize(gram, rhs)
        mixed, mix = combine(x, r, ids)
        single, one = combine(x, best, ids)
        predictions = np.stack(
            np.broadcast_arrays(mixed, single, full[-3], *self.other, a, p)
        )
        self.measure(i, t, predictions, p, y, u, v, w, sel)
        inc = (predictions - p) * (2 * y - p - predictions)
        rows = np.einsum("urn,lrn->nl", w, inc) / (4 * 64)
        np.add.at(self.hist[i], h, rows)
        _, first = np.unique(ids, return_index=True)
        group_h = h[first]
        np.testing.assert_array_equal(group_h[ids], h)
        np.add.at(self.gap[i], group_h, gap.reshape(len(a), -1).sum(0) / (4 * 64))
        check = lower.reshape(len(a), -1).sum(0) / (4 * 64)
        np.testing.assert_allclose(
            np.bincount(ids, rows[:, 0] - rows[:, -2]), check, atol=1e-12, rtol=0
        )
        self.usage += np.einsum("urn,lrnk->lk", w, np.stack((mix, one)))

    def finish(self, labs, ref):
        v = s.g.Study.finish(self, labs, ref)
        del v["counts"], v["pass"]
        np.testing.assert_allclose(
            self.hist.mean((0, 1)), v["means"], atol=1e-12, rtol=0
        )
        assert (self.hist[..., 0:1] >= self.hist[..., 1:3] - 1e-12).all()
        v["gap"] = float(self.gap.mean())
        v["upper"] = v["means"][0] + v["gap"]
        v["histories"] = self.hist.tolist()
        v["gapByHistory"] = self.gap.tolist()
        v["usage"] = (self.usage / self.usage.sum(1, keepdims=True)).tolist()
        return v


@torch.no_grad()
def report(root):
    history = source.ROOT / "rtm-autoresearch-5589-confirmation-mean-match.json"
    assert (
        source.sha(history) == PRIOR
        and source.sha(s.DEST) == json.loads(history.read_text())["source"]
    )
    assert source.sha(s.timing.DEST) == LOCK and source.sha(score.DEST) == REFERENCE
    old = json.loads(s.timing.DEST.read_text())
    direct = json.loads(score.DEST.read_text())
    assert direct["files"] == [source.sha(score.onset.path(i)) for i in range(8)]
    data, beta, parent = s.g.evaluate(root, Study, fit=s.solve)
    np.testing.assert_allclose(
        beta, json.loads(s.DEST.read_text())["beta"], atol=1e-12, rtol=0
    )
    for key, v in data.items():
        for label in ("blocks", "guards"):
            x = np.asarray(v[label])
            for n, actual, target in [
                (
                    5535,
                    x[..., 3:],
                    np.asarray(direct[key][label])[..., [*SLOTS, -2, -1]],
                ),
                (
                    5587,
                    x[..., [2, -2, -1]],
                    np.asarray(old[key][label])[..., [6, -2, -1]],
                ),
            ]:
                err = float(abs(actual - target).max())
                assert err < 1e-12
                v["errors"][label + str(n)] = err
        v["required"] = old[key]["required"]
        v["prediction"] = bool(v["means"][0] > v["means"][2] + 1e-5)
    return {
        "run": 5590,
        "registration": REG,
        "source": PRIOR,
        "timing": LOCK,
        "reference": REFERENCE,
        "names": NAMES,
        "actions": ACTIONS,
        "diagnosticOnly": NAMES[:3],
        "windows": parent["windows"],
        "axes": {
            "histories": "panel history name, gain vs first",
            "gapByHistory": "panel history, mixed optimality gap bound",
            "usage": "mixed single x action, weighted per request",
        },
        **data,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    torch.set_num_threads(1)
    doc = report(p.parse_args().root)
    s.r.pool.prev.cache.write(DEST, doc)
    print([doc[k]["prediction"] for k in ("R5264", "R5473")])

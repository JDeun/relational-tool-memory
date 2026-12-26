"""R5587. Hindsight timing bounds with one decision for each observed prefix."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_temporal_bound as prev
import torch

s = prev.s
REG = "20e4b2badfd77194975a2b1dfe8934156809ff59"
LOCK = "1e82657b8f09dc87a7b160072923646a85037f82d65d44f313ebe0550be5f0be"
DEST = s.source.ROOT / "rtm-autoresearch-5587-confirmation-temporal-timing.json"
NAMES = (
    "late",
    "atRefresh",
    "afterFirst",
    "everyQuery",
    "onceBinary",
    "once",
    "twoWrites",
    "observations",
    "anchor",
    "first",
)


def partitions(steps, flips, h, b, k):
    if (
        steps.ndim != 2
        or steps.shape[1] != 8
        or flips.shape[0] != len(steps)
        or (np.diff(steps.astype(int), axis=1) < 0).any()
    ):
        raise ValueError("Need ordered observations")
    due = steps[h, 5].astype(np.int64) + 2
    later = steps[h, 6]
    if (k < due).any():
        raise ValueError("Prediction before first write")
    masks = (
        (later > due) & (k > later),
        (later > due) & (k >= later),
        k > due,
        k >= due,
    )
    codes = flips[h, b].astype(np.int64)
    if ((codes < 0) | (codes >= 256)).any():
        raise ValueError("Invalid error path")

    def group(at):
        count = (steps[h] <= at[:, None]).sum(-1)
        prefix = codes & ((1 << count) - 1)
        # Within one history a count determines the observation time, including ties.
        ids = (h.astype(np.int64) * 9 + count) * 256 + prefix
        return np.unique(ids, return_inverse=True)[1].reshape(-1)

    keys = (group(due), group(np.where(masks[1], later, due)), group(k))
    for old, new in pairwise(keys):
        order = new.argsort()
        assert not ((np.diff(old[order]) != 0) & (np.diff(new[order]) == 0)).any()
    return masks, keys


def best_rate(a, b, binary=False):
    if (
        a.shape != b.shape
        or (a < 0).any()
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or ((a == 0) & (b != 0)).any()
    ):
        raise ValueError("Invalid moments")
    if binary:
        return (2 * b > a).astype(float)
    return np.divide(b, a, out=np.zeros_like(a, dtype=float), where=a > 0).clip(0, 1)


def grouped(a, p, y, w, ids, binary=False):
    if ids.shape != y.shape or w.shape != a.shape or (w < 0).any():
        raise ValueError("Incompatible groups")
    delta = p - a

    def collect(x):
        return np.stack([np.bincount(ids, line) for line in x])

    aa, bb = collect(w * delta**2), collect(w * delta * (y - a))
    rate = best_rate(aa, bb, binary)
    chosen = a + rate[:, ids] * delta
    expected = 2 * rate * bb - rate**2 * aa
    real = collect(w * (chosen - a) * (2 * y - chosen - a))
    np.testing.assert_allclose(expected, real, rtol=1e-11, atol=1e-13)
    assert (expected >= -1e-13).all()
    return chosen


class Study(s.Study):
    def __init__(self, *args):
        super().__init__(*args)
        self.out = np.zeros((*self.out.shape[:-1], len(NAMES)))
        self.rows = np.zeros((4, 256, len(NAMES)))
        self.coverage = np.zeros((4, 256, 4))

    def __call__(self, i, t, d, lab, streams, heads, values):
        if self.beta is not None:
            load = s.r.pool.fixed.transfer.read if self.new else s.source.read
            with load(f"{5233 + i}-replication-inputs") as f:
                steps, flips = f["steps"], f["flips"]
            np.testing.assert_array_equal(steps, self.z[f"steps{i}"])
            self.masks, self.keys = partitions(steps, flips, *d["index"])
        super().__call__(i, t, d, lab, streams, heads, values)

    def score(self, i, t, pred, rates, keep, h, p, y, u, v, w, sel):
        np.testing.assert_array_equal(keep, self.masks[0])
        a = pred[-2]
        top, gain = prev.bound(a, p, y, self.masks[-1])
        candidates = [np.where(m, top, a) for m in self.masks]
        for n in (-1, 0, 1, 2):
            cand = grouped(a, p, y, w.sum(0), self.keys[max(n, 0)], binary=n < 0)
            candidates.append(cand)
        result = np.stack([*candidates, a, pred[-1]])
        assert ((top - y) ** 2 <= (result - y) ** 2 + 1e-12).all()
        self.measure(i, t, result, p, y, u, v, w, sel)
        inc = (result - p) * (2 * y - result - p)
        rows = np.einsum("urn,lrn->nl", w, inc) / (4 * 64)
        np.add.at(self.rows[i], h, rows)
        area = w.sum((0, 1))[:, None] * np.stack(self.masks, axis=1) / (4 * 64)
        np.add.at(self.coverage[i], h, area)
        np.testing.assert_allclose(gain, (p - a) * (2 * y - p - a), atol=1e-14, rtol=0)

    def finish(self, labs, ref):
        v = s.g.Study.finish(self, labs, ref)
        for k in ("counts", "pass"):
            del v[k]
        np.testing.assert_allclose(
            self.rows.mean((0, 1)), v["means"], atol=1e-12, rtol=0
        )
        for k in ("blocks", "guards"):
            assert (
                np.diff(np.array(v[k])[..., [8, 0, 1, 2, 3]], axis=-1) >= -1e-12
            ).all()
        assert (np.diff(self.rows[..., [8, 4, 5, 6, 7, 3]], axis=-1) >= -1e-12).all()
        v["mass"] = self.coverage.mean((0, 1)).tolist()
        v["histories"] = self.rows.tolist()
        return v


@torch.no_grad()
def report(root):
    assert s.source.sha(prev.DEST) == LOCK and s.source.sha(s.DEST) == prev.LOCK
    old = json.loads(prev.DEST.read_text())
    res, beta, parent = s.g.evaluate(root, Study, fit=s.solve)
    np.testing.assert_allclose(
        beta, json.loads(s.DEST.read_text())["beta"], atol=1e-12, rtol=0
    )
    for name, v in res.items():
        prior = old[name]
        for key in ("blocks", "guards"):
            err = float(
                abs(
                    np.array(v[key])[..., [0, -2, -1]]
                    - np.array(prior[key])[..., [0, -2, -1]]
                ).max()
            )
            assert err < 1e-12
            v["errors"][key + "R5586"] = err
        assert abs(v["mass"][0] - prior["opportunity"]["eligible"]) < 1e-12
        v["required"] = prior["required"]
        v["aboveRequired"] = [m > v["required"] for m in v["means"]]
    return {
        "run": 5587,
        "registration": REG,
        "source": LOCK,
        "names": NAMES,
        "windows": parent["windows"],
        "diagnosticOnly": NAMES[:-2],
        "axes": {
            "mass": "weighted eligible fraction by timing, names 0 to 3",
            "histories": "panel history name, unscaled improvement over first",
            "harm": "vs first, grouped optima optimize the overall mean only",
        },
        "clearsBothMeans": [
            k
            for k, ok in zip(
                NAMES,
                np.logical_and(*(v["aboveRequired"] for v in res.values())),
                strict=True,
            )
            if ok
        ],
        **res,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    torch.set_num_threads(1)
    doc = report(p.parse_args().root)
    s.r.pool.prev.cache.write(DEST, doc)
    print(doc["clearsBothMeans"])

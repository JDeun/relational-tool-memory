"""R1525–26. Sweep every symmetric trust threshold with integer tangent bounds."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_trust_receipt_states as s
import torch

W = s.W
REF = s.anchor.post.panel.root / "rtm-autoresearch-1524-states.json"


def evidence(mass, a):
    t, side = a.T
    bit = ((np.arange(4)[None, :] >> side[:, None]) & 1).astype(bool)
    r = np.stack([(mass * sub[:, None, :]).sum(-1) for sub in (~bit, bit)], 1)
    z = np.log(r) - np.log(r[:, ::-1])
    return np.where(
        np.arange(z.shape[2]) >= t[:, None, None],
        z - np.take_along_axis(z, t[:, None, None], 2),
        0.0,
    )


def group(change, t):
    against = change <= -t
    seen = np.logical_or.accumulate(against, axis=-1)
    return np.where(
        against, 1, np.where(change >= t, np.where(seen, 4, 2), np.where(seen, 3, 0))
    )


def events(change):
    # A site can change on its own magnitude and the largest earlier refutation.
    earlier = np.maximum.accumulate(-change, axis=-1).ravel()
    transitions = {}
    for j, (c, r) in enumerate(
        zip(change.ravel().tolist(), earlier.tolist(), strict=True)
    ):
        before = 0
        for t in sorted({abs(c), r}, reverse=True):
            if t <= 0:
                continue
            now = (
                1
                if c <= -t
                else (4 if r >= t else 2)
                if c >= t
                else (3 if r >= t else 0)
            )
            transitions.setdefault(t, []).append((j, before, now))
            before = now
    return [(t, transitions[t]) for t in sorted(transitions, reverse=True)]


def sweep(slope, ev):
    k = slope.shape[1]
    sums = np.zeros((5, k), dtype=object)
    sums[0] = slope.sum(0)
    values = [int(max(sums[0]))]
    for _, rows in ev:
        for j, i, f in rows:
            if i != f:
                sums[i] -= slope[j]
                sums[f] += slope[j]
        values.append(sum(int(max(row)) for row in sums))
    return values


def tangent(p, y, v, g, proof):
    n, l, _, h, k = v.shape
    assert np.isin(y, [0, 1]).all()
    contact = np.asarray(proof["contacts"], dtype=object)
    prob = np.asarray(proof["adversary"], dtype=object)
    assert prob.shape == (n, l + 1) and contact.shape == (5, k)
    for w in (contact, prob):
        assert (
            (w.sum(1) == W).all()
            and w.min() >= 0
            and all(type(t) is int for t in w.flat)
        )
    base = np.broadcast_to(p[:, :, None, :, None], (*v.shape[:-1], 1))
    values, d = s.exact.dyadic(np.concatenate((base, v), -1))
    delta = values[..., 1:] - values[..., :1]
    residual = y[:, :, None].astype(object) * d - values[..., 0]
    mass = np.stack([W - prob[:, 1:], prob[:, 1:]], 2)[..., None]
    z = (delta * contact[g]).sum(-1)
    intercept = int((mass * z * z).sum())
    slopes = (2 * W * mass * (W * residual - z))[..., None] * delta
    return intercept, slopes.reshape(-1, k), n * l * h * d * d * W**3


def evaluate(p, y, v, change, source, limit=8):
    ev = events(change)
    thresholds = [np.inf] + [t for t, _ in ev]
    threshold = np.log(2.0)
    proof = source
    best = None
    records = []
    selected = []
    for i in range(limit + 1):
        g = group(change, threshold)
        c, u, den = tangent(p, y, v, g, proof)
        bounds = [c + a for a in sweep(u, ev)]
        pos = sum(t >= threshold for t, _ in ev)
        assert bounds[pos] == int(proof["upper"]["numerator"]) and den == int(
            proof["upper"]["denominator"]
        )
        if best is None:
            best = bounds
        else:
            best = list(map(min, best, bounds))
        worst = max(best)
        j = best.index(worst)
        left = sum(2000 * t >= den for t in best)
        records.append(
            {
                "threshold": float(threshold) if np.isfinite(threshold) else None,
                "index": int(pos),
                "open": left,
                "maxIndex": j,
                "upper": s.base.fraction(worst, den),
                "lower": proof["lower"],
            }
        )
        if i:
            selected.append(proof)
        if not left or not proof["lower"]["below"] or i == limit:
            break
        threshold = thresholds[j]
        proof = s.solve(p, y, v, group(change, threshold), 5)
    return {
        "intervals": len(best),
        "history": records,
        "additional": selected,
        "upperHash": s.anchor.post.digest([str(u) for u in best]),
        "bestFeasible": max(row["lower"]["gain"] for row in records),
        "below": not records[-1]["open"],
    }


def run(raw):
    ref = json.loads(REF.read_bytes())
    keys, v, _, groups = s.inputs(raw)
    assert (
        ref["source"] == s.LOCK
        and keys == ref["columns"]
        and ref["basis"] == s.anchor.score.err.LOCK
    )
    a = raw["policies"]["off"]
    bit = raw["flags"][np.arange(len(a)), a[:, 1]].astype(int)
    t = evidence(raw["mass"], a)
    change = np.stack([s.select(t, bit), s.select(t, 1 - bit)], 1)
    np.testing.assert_array_equal(groups, group(change, np.log(2.0)))
    out = {}
    for name, sl in s.anchor.score.err.PANELS.items():
        args = [
            x.reshape(16, 16, *x.shape[1:])[sl]
            for x in (raw["base"], raw["labels"], v, change)
        ]
        out[name] = evaluate(*args, ref["results"][name]["5"])
    return {
        "runs": [1525, 1526],
        "newTargets": 0,
        "reference": s.anchor.post.digest(ref),
        "results": out,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("basis", type=Path)
    torch.set_num_threads(1)
    s.anchor.post.b.decoder.print_report(
        run(s.anchor.score.err.inputs(parser.parse_args().basis))
    )

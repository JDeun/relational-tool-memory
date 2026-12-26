"""R2409–2411. Exhaust the upper envelopes of the frozen retrieval scores."""

import json
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from fractions import Fraction

import numpy as np
import rtm_carry_online_current_rank_score as score
import torch

prior = score.previous
REF = "e0dbfb7e67f466fade531d1b9769ed6db693806a75770d8ca26c1256f7badef4"


def envelope(a, b):
    # Treat every input binary64 intercept and slope as an exact rational.
    lines = list(zip(map(Fraction, a), map(Fraction, b), strict=True))
    cuts = {Fraction(0), Fraction(1)}
    for i, (c, d) in enumerate(lines):
        for g, h in lines[:i]:
            if d != h:
                x = (g - c) / (d - h)
                if 0 < x < 1:
                    cuts.add(x)

    def best(x, side):
        return max((c + x * d, side * d, j) for j, (c, d) in enumerate(lines))[2]

    return [(x, best(x, 0), best(x, int(x < 1))) for x in sorted(cuts)]


def sweep(a, b, stop, delta, weight):
    # delta[h,j] is the complete metric vector for switching row h to j.
    events = defaultdict(list)
    first = np.empty(len(stop), int)
    last = np.empty(len(stop), int)
    for i, n in enumerate(stop + 1):
        entries = envelope(a[i, :n], b[i, :n])
        j = first[i] = entries[0][1]
        for x, at, right in entries:
            events[x]
            if at != j or at != right:
                events[x].append((i, j, at, right))
            j = right
        last[i] = j
    delta = np.concatenate(
        [delta, ((np.arange(4) != first[:, None]) * weight[:, None])[..., None]],
        axis=-1,
    ).astype(np.longdouble)
    rows = np.arange(len(first))
    total = delta[rows, first].sum(0)
    values = []
    labels = []
    prev = None
    for x, updates in sorted(events.items()):
        if prev is not None:
            labels.append((prev, x))
            values.append(total.copy())
        for i, j, k, _ in updates:
            total += delta[i, k] - delta[i, j]
        labels.append((x, x))
        values.append(total.copy())
        for i, _, k, j in updates:
            total += delta[i, j] - delta[i, k]
        prev = x
    np.testing.assert_allclose(total, delta[rows, last].sum(0), rtol=0, atol=1e-14)
    return first, last, labels, np.asarray(values, dtype=float)


def contributions(replay, steps, stop):
    base, q = replay[:2]
    method = prior.trial.review.previous
    _, masks = method.risks(base[None])
    y = method.score.prior.prev.source.direct.load()[3].reshape(384, 1, 64)
    due = steps[np.arange(384)[:, None], stop] + 2
    diff = (base - y) ** 2 - (q[1:5] - y) ** 2
    diff *= np.arange(64) >= due[..., None]
    diff *= score.test.W[:, None]
    metrics = []
    for phase in prior.dev.PHASES:
        m = masks[phase]
        metrics.append((diff * m.reshape(384, 1, 64)).sum(-1) / m.sum())
    for phase in prior.dev.PROTECTED:
        for p in range(3):
            m = masks[phase] & (np.arange(3)[:, None, None] == p)
            metrics.append((diff * m.reshape(384, 1, 64)).sum(-1) / m.sum())
    return np.stack(metrics, -1).reshape(4, -1, len(metrics)).transpose(1, 0, 2), masks[
        "returnedRule"
    ].sum((1, 2))


def profile(replay, steps, stop, grid, s, ref):
    i, j = np.indices(stop.shape)
    a = np.log(grid[i, j, stop, :, 0] + 1e-5)
    b = 2 * np.tanh(score.expand(s, stop))
    delta, counts = contributions(replay, steps, stop)
    first, last, labels, v = sweep(
        a.reshape(-1, 4),
        b.reshape(-1, 4),
        stop.ravel(),
        delta,
        np.tile(score.test.W, 384) / 384,
    )
    chosen = prior.choices(grid, stop, {"internal": b})
    np.testing.assert_array_equal(first, chosen["updated"].ravel())
    np.testing.assert_array_equal(last, chosen["internal"].ravel())
    gains = ref["gains"]
    expected = [ref["brier"]["none"] - ref["brier"]["internal"]]
    expected.extend(
        x for k in prior.dev.PROTECTED for x in ref["protected"][k]["panelMeans"]
    )
    np.testing.assert_allclose(
        v[-1, 1], np.dot(v[-1, 8:11], counts) / counts.sum(), atol=1e-13, rtol=0
    )
    np.testing.assert_allclose(v[-1, [0, *range(2, 11)]], expected, atol=1e-13, rtol=0)
    np.testing.assert_allclose(
        v[-1, :2] - v[0, :2],
        [gains["updated"][k]["mean"] for k in prior.dev.PHASES],
        atol=1e-13,
        rtol=0,
    )
    np.testing.assert_allclose(
        v[-1, -1], gains["updated"]["changed"], atol=1e-13, rtol=0
    )
    best = [
        min(gains, key=lambda k: gains[k][phase]["mean"]) for phase in prior.dev.PHASES
    ]
    limit = v[-1, :2] - [
        gains[k][phase]["mean"] for k, phase in zip(best, prior.dev.PHASES, strict=True)
    ]
    # Published gains are control error minus the frozen internal error.
    direct_best = min(ref["brier"][k] for k in gains)
    assert ref["brier"][best[0]] == direct_best
    np.testing.assert_allclose(
        limit[0], ref["brier"]["none"] - direct_best, rtol=0, atol=1e-13
    )
    assert all(
        np.all(limit >= v[-1, :2] - [row[k]["mean"] for k in prior.dev.PHASES])
        for row in gains.values()
    )
    margin = v[:, :2] - limit
    change = v[:, -1] >= 0.01
    safe = v[:, 2:-1].min(1) >= 0
    both = margin.min(1) > 0

    def peak(u, mask):
        if not mask.any():
            return None
        idx = int(np.argmax(np.where(mask, u, -np.inf)))
        lo, hi = labels[idx]
        return {
            "from": str(lo),
            "to": str(hi),
            "lambda": float((lo + hi) / 2),
            "changed": float(v[idx, -1]),
            "overUpdated": (v[idx, :2] - v[0, :2]).tolist(),
            "overBest": margin[idx].tolist(),
            "protection": v[idx, 2:-1].reshape(3, 3).tolist(),
        }

    return {
        "points": (len(v) + 1) // 2,
        "intervals": len(v) // 2,
        "bestControls": best,
        "changed": int(change.sum()),
        "protected": int(safe.sum()),
        "bothMeans": int(both.sum()),
        "possible": int((change & safe & both).sum()),
        "bestOverall": peak(v[:, 0], change),
        "bestReturn": peak(v[:, 1], change),
        "bestJoint": peak(margin.min(1), change),
        "bestProtection": peak(v[:, 2:-1].min(1), change),
        "bestSafe": peak(margin.min(1), change & safe),
    }


def report(replay):
    path = score.train.PATH.with_name("rtm-autoresearch-2408-rank.json")
    assert score.model.sha(path) == REF
    ref = json.loads(path.read_text())
    ctx = score.test.prepare(replay)
    raw, _ = score.validate(ref["source"], ctx[2])
    with np.load(prior.memory.PATH) as f:
        grid = f["grid"]
    early = ctx[4]["internal"]
    profiles = {
        k: profile(replay, ctx[1], stop, grid, raw["internal"], ref["profiles"][k])
        for k, stop in (("alarm", early), ("fourth", np.full_like(early, 3)))
    }
    return {"run": 2411, "source": REF, "profiles": profiles}


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(prior.trial.prior.replay())
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))

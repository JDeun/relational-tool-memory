"""R2903–2907. Common shrinkage of the verified update after new evidence."""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_response_limits as bounds
import torch

prev, old, read = bounds.prev, bounds.old, bounds.read
METHODS = ("gated", "gatedDirect", "relationOff")
RATE = 0.2


def curve(y, b, p, eligible):
    change = (b - p) * eligible
    residual = p - y
    a = (b - y) ** 2 - residual**2
    linear = -2 * residual * change
    penalty = change**2
    ref = p + RATE * change
    np.testing.assert_allclose(
        a + RATE * (linear - RATE * penalty),
        (b - y) ** 2 - (ref - y) ** 2,
        atol=1e-14,
        rtol=0,
    )
    return np.stack([a, linear, penalty])


def feasible(c, l, q):
    assert q >= 0
    if q == 0:
        if l == 0:
            return [0.0, 1.0] if c >= 0 else None
        lo, hi = (-c / l, 1.0) if l > 0 else (0.0, -c / l)
    else:
        det = l * l + 4 * q * c
        if det < 0:
            return None
        big = (l + np.copysign(np.sqrt(det), l)) / 2
        lo, hi = sorted((big / q, -c / big if big else 0.0))
    lo = max(float(lo), 0.0)
    hi = min(float(hi), 1.0)
    return [lo, hi] if lo <= hi else None


def intersect(intervals):
    if any(v is None for v in intervals):
        return None
    lo = max(v[0] for v in intervals)
    hi = min(v[1] for v in intervals)
    return [lo, hi] if lo <= hi else None


def rows(n, lock, ids, methods, scalar, idx):
    pred, _ = prev.prev.forecasts(n, methods, scalar, idx)
    values, _ = prev.policy.policy(n, pred)
    d, stops, pair, live, _, _ = read.load(n)
    y, masks = bounds.outcomes(n, lock, ids)
    h, p = np.indices((256, 9))
    totals = []
    for t, stop in enumerate(stops):
        row = dict(zip(("gated", *prev.policy.CONTROLS), values[t], strict=True))
        pos = h, p, stop
        eligible = pair[pos][..., 0, 1, 3].astype(bool)[..., None] & live[pos]
        assert not (eligible & (np.arange(64) < d["steps"][h, stop, None] + 2)).any()
        b = row["none"]
        adjusted = np.stack([row[k] + RATE * (b - row[k]) * eligible for k in METHODS])
        count, err = prev.prev.score.trial.prefix.audit(
            np.moveaxis(adjusted, 0, -1), d["steps"], d["flips"]
        )
        assert count > 0 and err < 1e-10
        v = np.stack([curve(y[:, None], b, row[k], eligible) for k in METHODS])
        totals.append(np.einsum("mkhpt,p->mkht", v, old.W))
    return np.einsum("smkht,lht->smklh", np.stack(totals), masks), masks.sum(-1)


def report(lock):
    path = bounds.ROOT / "rtm-autoresearch-2902-limits.json"
    assert prev.fit.model.sha(path) == lock
    prior = json.loads(path.read_text())
    baseline = bounds.ROOT / "rtm-autoresearch-2769-verification.json"
    assert prev.fit.model.sha(baseline) == old.BASELINE
    hashes = json.loads(baseline.read_text())["hashes"]
    methods, scalar, idx, _ = prev.prev.material(prev.skip.LOCK)
    ids = set()
    stats = []
    for i, n in enumerate(read.panels.TRIALS):
        stats.append(rows(n, hashes[i], ids, methods, scalar, idx[i]))
        print(n, len(ids), file=sys.stderr, flush=True)
    assert len(ids) == 81920
    num, den = [np.stack(x) for x in zip(*stats, strict=True)]
    results = {}
    intervals = {k: [] for k in METHODS}
    for i, env in enumerate(("usual", "shifted")):
        sl = slice(i * 128, (i + 1) * 128)
        for t, schedule in enumerate(old.cohorts.SCHEDULES):
            for r, phase in enumerate(bounds.PHASES):
                key = f"{env}/{schedule}/{phase}"
                b = den[:, r, sl].sum()
                mean = num[:, t, :, :, r, sl].sum((0, -1)) / b
                assert b == prior["rows"][key]["n"]
                ref = prior["rows"][key]["means"]
                c, l, q = mean[0]
                assert abs(c - ref["actual"]) < 1e-13
                assert abs(c + l - q - (ref["actual"] - ref["wrongLater"])) < 1e-13
                row = {}
                for name, (c, l, q) in zip(METHODS, mean, strict=True):
                    span = feasible(c, l, q)
                    if r > 0:
                        intervals[name].append(span)
                    row[name] = {
                        "before": c,
                        "linear": l,
                        "penalty": q,
                        "after": c + RATE * (l - RATE * q),
                        "span": span,
                    }
                results[key] = row
    assert all(len(v) == 20 for v in intervals.values())
    return {
        "run": 2907,
        "source": lock,
        "rate": RATE,
        "ids": len(ids),
        "rows": results,
        "feasible": {k: intersect(v) for k, v in intervals.items()},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), indent=2, sort_keys=True, allow_nan=False))

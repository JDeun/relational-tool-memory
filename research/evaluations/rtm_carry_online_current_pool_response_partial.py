"""R2987–2992. Evaluate half-trust and intersect the exact quadratic constraints."""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_response_deferral as wait
import torch

prev = wait.prev
COLUMNS = ("keep", "wait", "waitMatch", "half", "halfMatch", "D", "DMatch")


def interval(a, b, d):
    """u in [0,1] with (1-u)a + ub + u(1-u)d >= 0."""
    assert d >= 0
    if min(a, b) >= 0:
        return [0.0, 1.0]
    if d == 0:
        if max(a, b) < 0:
            return None
        return [0.0, a / (a - b)] if a >= 0 else [-a / (b - a), 1.0]
    if b == 0:
        low = -a / d
        return [min(1.0, low), 1.0]
    linear = b - a + d
    disc = linear**2 + 4 * d * a
    if disc < 0:
        return None
    q = 0.5 * (linear + np.copysign(np.sqrt(disc), linear))
    if q == 0:
        return [0.0, 0.0]
    lo, hi = sorted([q / d, -a / q])
    lo, hi = max(0.0, lo), min(1.0, hi)
    return None if hi < lo else [float(lo), float(hi)]


def constraints(rows, j):
    ranges = {}
    for key, row in rows.items():
        x = row["means"]["internal"]
        target = max(0.0, x[0]) if key.endswith(("/all", "/matchedReturn")) else 0.0
        a, b, d = x[1 + j] - target, x[0] - target, x[5 + j]
        lim = interval(a, b, d)
        if lim is not None:
            for u in lim:
                assert (1 - u) * a + u * b + u * (1 - u) * d >= -1e-14
        ranges[key] = lim
    joint = None
    if all(v is not None for v in ranges.values()):
        low = max(v[0] for v in ranges.values())
        high = min(v[1] for v in ranges.values())
        if low <= high:
            joint = [low, high]
    return {"allowed": ranges, "joint": joint}


def evaluate(n, row):
    original, b, y, masks, steps, flips = row[0][1]
    base = b[:, None, :, None, :]
    endpoints = wait.decide(original, base, *wait.timing(n))
    p, q = endpoints[..., :1, :], endpoints[..., 1:, :]
    mid = (p + q) / 2
    checks = []
    for t in range(2):
        v = mid[:, t].transpose(0, 1, 4, 2, 3).reshape(256, 9, 64, -1)
        count, err = prev.prev.prev.score.trial.prefix.audit(v, steps, flips)
        assert count > 0 and err < 1e-10
        checks.append([count, err])
    preds = np.concatenate((endpoints, mid), -2)
    target = y[:, None, None, None, None, :]
    gain = (base[..., None, :] - target) ** 2 - (preds - target) ** 2
    delta = (p - q) ** 2
    identity = (gain[..., :1, :] + gain[..., 1:3, :]) / 2 + delta / 4
    error = float(abs(gain[..., 3:, :] - identity).max())
    assert error < 1e-14
    scores = np.einsum("hspmkt,p->hsmkt", np.concatenate((gain, delta), -2), prev.old.W)
    return (np.einsum("hsmkt,lht->hslmk", scores, masks), masks.sum(-1)), checks, error


def aggregate(scores, src):
    num, den = (np.stack(q) for q in zip(*scores, strict=True))
    for i, env in enumerate(("usual", "shifted")):
        sl = slice(i * 128, (i + 1) * 128)
        for t, schedule in enumerate(prev.old.cohorts.SCHEDULES):
            for r, phase in enumerate(prev.bounds.PHASES):
                key = f"{env}/{schedule}/{phase}"
                count = den[:, r, sl].sum(-1)
                ref = src["rows"][key]
                np.testing.assert_array_equal(count, ref["counts"])
                a = num[:, sl, t, r].sum(1)
                by = a / count[:, None, None]
                m = a.sum(0) / count.sum()
                yield key, ref, count, by, m


def report(lock):
    path = prev.ROOT / "rtm-autoresearch-2986-deferral.json"
    assert prev.fit.model.sha(path) == lock
    src = json.loads(path.read_text())
    scores = []
    checks = {}
    errors = []
    for n, row in zip(prev.TRIALS, prev.load(), strict=True):
        s, checks[n], err = evaluate(n, row)
        scores.append(s)
        errors.append(err)
    rows = {}
    for key, ref, count, by, m in aggregate(scores, src):
        np.testing.assert_allclose(
            by[:, :, :3], np.array(ref["byTrial"])[:, :, :3], rtol=0, atol=1e-13
        )
        gap = by[:, :, :5] - by[:, :1, :5]
        np.testing.assert_allclose(
            gap, np.broadcast_to(gap[:, :, :1], gap.shape), atol=1e-13, rtol=0
        )
        rows[key] = {
            "counts": count.tolist(),
            "byTrial": by.tolist(),
            "means": dict(zip(prev.MODELS, m.tolist(), strict=True)),
        }
    feasible = {k: constraints(rows, j) for j, k in enumerate(COLUMNS[3:5])}
    return {
        "run": 2992,
        "source": lock,
        "columns": COLUMNS,
        "trials": prev.TRIALS,
        "models": prev.MODELS,
        "checks": checks,
        "maxError": max(errors),
        "feasible": feasible,
        "rows": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))

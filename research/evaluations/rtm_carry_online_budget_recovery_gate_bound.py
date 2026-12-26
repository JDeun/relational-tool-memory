"""R4753. Label-aware upper bounds, never used as predictions or training data."""

import json

import numpy as np
import rtm_carry_online_budget_recovery_score as trial
import torch

prior = trial.prior
blend = trial.blend
REGISTER = "08be8db670efe344386e253eae71f911b5920d26"
METHODS = ("off", "openRead", "openRequest", "allRead", "allRequest")


def best(error, lower, upper, mask):
    # Separate nonnegative distances from zero towards either endpoint.
    options = []
    for slope in (lower, upper):
        b = np.sum(np.where(mask, error * slope, 0), axis=-1)
        c = np.sum(np.where(mask, slope**2, 0), axis=-1)
        r = np.divide(b, c, out=np.zeros_like(c), where=c > 0).clip(0, 1)
        gain = (2 * b - c * r) * r
        delta = slope * r[..., None]
        check = np.where(mask, error**2 - (error - delta) ** 2, 0).sum(-1)
        np.testing.assert_allclose(check, gain, atol=2e-14, rtol=1e-13)
        assert np.all(gain >= np.maximum(0, 2 * b - c) - 1e-15)
        options.append(gain)
    return np.maximum(*options)


def panel_bounds(panel, i, t, table, cap, features, coeff):
    n, p, q, w, y, v, *_ = panel
    a = p[t]
    with np.load(blend.train.state.path(i + 5)) as z:
        steps = z["steps"]
    u = steps[:, 5] + 2
    np.testing.assert_array_equal(v, steps[:, 6])
    ab, ba = prior.score.study.cross_predictions(i)[:, t]
    move, early, key = prior.fit.cells(a, q[t], ab, ba, u, v)
    loc = trial.src.index(features, n, t, u, v)
    side = (move < 0).astype(int)
    when = np.arange(64)
    late = (v > u)[:, None, None] & (when >= v[:, None, None])
    age = (when - np.where(late, v[:, None, None], u[:, None, None])).clip(0)
    m = np.minimum(
        table[2 * (age + 64 * late) + (move > 0)], np.where(early, cap[key], 1.0)
    )
    x = coeff[loc, side]
    e = m + m * x[..., 0] + (1 - m) * x[..., 1]
    shift = move * (3 * e + m) / 4
    assert np.max(abs(np.where(when < u[:, None, None], move, 0))) < 1e-14
    err = y[:, None] - a - shift
    base = (2 * (y[:, None] - a) - shift) * shift
    lo, hi = -move * m / 4, move * (1 - m) / 4
    left, right = np.minimum(lo, hi), np.maximum(lo, hi)
    hit = err.clip(left, right)
    lift = hit * (2 * err - hit)
    gate = trial.rule.choose(features["x"])[loc]
    assert lift.min() >= 0

    def bound(mask):
        valid = mask[:, None, :]
        start = np.where(valid, base, 0).sum(-1)
        result = [start]
        for permit in (gate, np.ones_like(gate)):
            use = valid & permit
            shared = sum(
                best(err, lo, hi, use & (late == r) & (side == s))
                for r in (0, 1)
                for s in (0, 1)
            )
            free = np.where(use, lift, 0).sum(-1)
            assert (shared <= free + 1e-14).all()
            result.extend((start + shared, start + free))
        assert np.all(result[1] <= result[3] + 1e-14) and np.all(
            result[2] <= result[4] + 1e-14
        )
        return (np.stack(result) * w[t]).sum(-1)

    return bound


def report():
    ref, (features, table, cap, old, _), files = trial.inputs(True)
    assert not files
    _, coeff, _ = blend.coefficients(old)
    rows = {}
    keys = []
    errors = []
    for i, (panel, meta) in enumerate(
        zip(prior.score.prior.panels(), prior.score.study.old.metadata(), strict=True)
    ):
        n = panel[0]
        assert n == meta[0]
        for t, name in enumerate(prior.score.factor.seal.SCHEDULES):
            bound = panel_bounds(panel, i, t, table, cap, features, coeff)
            for part, mask in meta[2].items():
                sums = bound(mask)
                for j, env in enumerate(("usual", "shifted")):
                    sl = slice(128 * j, 128 * (j + 1))
                    key = f"{n}/{env}/{name}/{part}"
                    row = sums[:, sl].sum(-1) / mask[sl].sum()
                    baseline = ref["rows"][key]
                    errors.append(abs(row[0] - baseline[1]))
                    assert row[1] + 1e-14 >= max(baseline[:7])
                    rows[key] = row.tolist()
                    if part != "all":
                        keys.append(key)
    assert len(rows) == 72 and len(keys) == 60 and max(errors) < 1e-15
    return {
        "registration": REGISTER,
        "run": 4753,
        "source": trial.train.LOCK,
        "methods": METHODS,
        "rows": rows,
        "maxError": max(errors),
        "unrecoverable": {
            m: [k for k in keys if rows[k][j] < -1e-12] for j, m in enumerate(METHODS)
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))

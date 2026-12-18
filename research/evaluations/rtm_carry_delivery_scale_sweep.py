"""R1968. Sweep a shared finite nonnegative multiplier with exact tie handling."""

import json
import sys

import numpy as np
import rtm_carry_delivery_duration_score as current
import torch

model = current.model
prior = current.old.prior
data = model.data


def events(b, u):
    # Initially use b alone. At threshold zero a downward move is still pending.
    feasible = (abs(b) < 2) & (u != 0)
    thresholds = np.full_like(b, np.inf, dtype=float)
    thresholds[feasible] = -np.arctanh(b[feasible] / 2) / u[feasible]
    thresholds[(thresholds < 0) | ((thresholds == 0) & (u > 0))] = np.inf
    return thresholds, u < 0


def select(b, levels, down, t, after):
    switched = (levels < t) | ((levels == t) & (~down | after))
    hit = (b >= 0) ^ switched
    return np.concatenate([hit, np.ones_like(hit[:, :1])], 1).argmax(1)


def sweep(b, u, g, w):
    # Each row is a possible received path. First compute per-row reward changes.
    n, d = b.shape
    assert u.shape == b.shape and g.shape == (n, d + 1) and w.shape == (n,)
    levels, down = events(b, u)
    idx = np.arange(n)
    origin = select(b, levels, down, 0.0, False)
    one = select(b, levels, down, 1.0, False)
    reward = g[idx, origin]
    start = reward @ w
    order = np.lexsort((down, levels), axis=1)
    hit = np.concatenate([b >= 0, np.ones((n, 1), bool)], axis=1)
    shifts = []
    for col in order.T:
        valid = np.isfinite(levels[idx, col])
        hit[idx, col] ^= valid
        next_reward = g[idx, hit.argmax(1)]
        shifts.append((next_reward - reward) * w)
        reward = next_reward
    moves = np.stack(shifts, axis=1)
    levels_sorted = np.take_along_axis(levels, order, axis=1)
    down_sorted = np.take_along_axis(down, order, axis=1)
    finite = np.isfinite(levels_sorted)
    ts, late = levels_sorted[finite], down_sorted[finite]
    if not len(ts):
        return origin, one, 0.0, False, 0.0, 1
    # Group changes at exactly the same point before comparing attainable values.
    perm = np.lexsort((late, ts))
    ts, late = ts[perm], late[perm]
    ends = np.r_[((ts[1:] != ts[:-1]) | (late[1:] != late[:-1])), True]
    change = moves[finite][perm].cumsum()[ends]
    best = change.argmax()
    if change[best] <= 0:
        return origin, one, 0.0, False, 0.0, len(change) + 1
    t = float(ts[ends][best])
    after = bool(late[ends][best])
    pick = select(b, levels, down, t, after)
    gain = float(g[idx, pick] @ w - start)
    assert abs(gain - change[best]) < 1e-10
    return origin, one, t, after, gain, len(change) + 1


def report(lock):
    path = data.PATH.with_name("rtm-autoresearch-1967-duration.json")
    assert data.sha(path) == lock
    raw = json.loads(path.read_text())
    doc, base, p, ranks, _ = current.load(raw["source"])
    risk = raw["rows"]["mixture"]["brier"]
    x = model.prior.policy.batch()[-1]
    b = model.prior.policy.logits(x, torch.zeros_like(x[..., 1, 5])).numpy()
    index = data.INDEX.T
    a = b[:, index].reshape(-1, 7)
    y = prior.trial.prior.prev.source.direct.load()[3].reshape(384, 64)
    q = prior.trial.scenarios()[-1]
    gains, weights = [], []
    for i, (_, slot) in enumerate(doc["decisions"]):
        values, flips = data.bound.suffix(base, p, i, y[i])
        gains.append(
            np.stack(
                [v[k, data.run.IDS] for v, k in zip(values, slot[4:], strict=True)],
                axis=1,
            )
        )
        weights.append(q[flips])
    g = np.concatenate(gains)
    w = np.concatenate(weights)
    off = doc["decisions"][:, 0, 0].ravel()
    results = {}
    idx = np.arange(len(w))
    for start, file in ((0, model.PATH), (6, model.prior.PATH)):
        with np.load(file, allow_pickle=False) as f:
            scores = model.prior.contrast(torch.from_numpy(f["scores"])).numpy()
        for col in (0, 5):
            name = current.NAMES[start + col]
            u = scores[col][:, index].reshape(-1, 7)
            rows = {}
            for key, ids in zip(
                ("all", "first", "second", "third"),
                [idx, *np.split(idx, 3)],
                strict=True,
            ):
                zero, one, t, after, gain, count = sweep(a[ids], u[ids], g[ids], w[ids])
                np.testing.assert_array_equal(zero, off[ids])
                np.testing.assert_array_equal(one, ranks[start + col].ravel()[ids])
                divisor = w[ids].sum() * 64
                actual = float((g[ids, one] - g[ids, zero]) @ w[ids] / divisor)
                if key == "all":
                    assert abs(actual - (risk["adaptive"] - risk[name])) < 1e-12
                assert gain / divisor >= max(0, actual) - 1e-12
                rows[key] = {
                    "gain": gain / divisor,
                    "actual": actual,
                    "boundary": t,
                    "rightLimit": after,
                    "states": count,
                }
            results[name] = rows
    return {
        "run": 1968,
        "development": True,
        "source": lock,
        "newTargets": 0,
        "hindsight": True,
        "results": results,
        "predictionMet": all(
            min(v[k]["gain"] for k in ("first", "second", "third")) < 0.0005
            for v in results.values()
        ),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))

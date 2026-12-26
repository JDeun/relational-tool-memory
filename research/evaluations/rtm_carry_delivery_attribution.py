"""R1959. Account for timing differences on reached prefixes of development histories."""

import json

import numpy as np
import rtm_carry_delivery_center_score as score
import rtm_carry_delivery_stopping_bound as bound
import torch

LOCK = "274da8dca7f81ae07c02e78aabf169735d722ad6dec4cf0476e17a8c784529db"
REF = "74a79245aedfb5a5cee427781a79d57a9a0bf6eaa1cb00a6f7481e3be8bbd718"
NAMES = (
    "internal",
    "mlp",
    "advantage_internal",
    "advantage_mlp",
    "centered_internal",
    "centered_mlp",
)
run = score.run


def decompose(g, weights, hit, ranks):
    depth, width = g.shape
    assert width == 2**depth and hit.shape == (depth - 1, width)
    assert ranks.shape[1] == width and 0 <= ranks.min() <= ranks.max() < depth
    assert (
        weights.shape == (width,)
        and (weights >= 0).all()
        and abs(weights.sum() - 1) < 1e-12
    )
    trace = np.zeros((len(ranks), 2, width))
    parts = np.zeros((len(ranks), 2, 3))
    # V follows the reference from the next stage, even past its first actual stop.
    v = g[-1]
    for j in reversed(range(depth - 1)):
        size = 2 ** (j + 1)
        event = np.stack([(ranks == j) & ~hit[j], (ranks > j) & hit[j]], axis=1)
        assert not np.ptp(
            event.astype(int).reshape(len(ranks), 2, -1, size), axis=2
        ).any()
        change = event * np.stack([g[j] - v, v - g[j]])
        trace += change
        # Average over all continuations before measuring positive/negative contributions.
        mass = (change * weights).reshape(len(ranks), 2, -1, size).sum(2)
        parts[:, :, 0] += event @ weights
        parts[:, :, 1] += mass.clip(min=0).sum(2)
        parts[:, :, 2] += mass.clip(max=0).sum(2)
        v = np.where(hit[j], g[j], v)
    chosen = g[ranks, np.arange(width)]
    np.testing.assert_allclose(trace.sum(1), chosen - v, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        parts[:, :, 1:].sum((1, 2)), (chosen - v) @ weights, rtol=0, atol=1e-12
    )
    return parts, chosen @ weights


def summary(parts):
    by_action = {}
    for action, row in zip(("earlier", "defer"), parts.mean(0), strict=True):
        by_action[action] = {
            "events": float(row[0]),
            "positive": float(row[1]),
            "negative": float(row[2]),
            "net": float(row[1] + row[2]),
        }
    return {
        "actions": by_action,
        "net": float(parts[:, :, 1:].sum((1, 2)).mean()),
        "positive": float(parts[:, :, 1].sum(1).mean()),
    }


def report():
    path = score.data.PATH.with_name("rtm-autoresearch-1958-centered.json")
    assert score.data.sha(path) == REF
    raw = json.loads(path.read_text())
    assert raw["source"] == LOCK
    risk = raw["rows"]["mixture"]["brier"]
    doc, base, p, all_ranks, _ = score.load(LOCK)
    x = score.policy.batch()[-1].numpy()
    y = score.trial.prior.prev.source.direct.load()[3].reshape(384, 64)
    q = score.trial.scenarios()[-1]
    ranks = all_ranks[[score.NAMES.index(k) for k in NAMES]]
    rows = []
    totals = []
    for i, (rank, slot) in enumerate(doc["decisions"]):
        hit = x[i, score.data.INDEX, 1, 5] >= 0.01
        np.testing.assert_array_equal(
            np.vstack([hit, np.ones(256, bool)]).argmax(0), rank[0]
        )
        gains, flips = bound.suffix(base, p, i, y[i])
        g = np.stack([v[k, run.IDS] for v, k in zip(gains, slot[4:], strict=True)])
        parts, chosen = decompose(g, q[flips], hit, ranks[:, i])
        rows.append(parts)
        totals.append(chosen)
    parts = np.stack(rows, axis=1)
    assert parts.shape == (6, 384, 2, 3)
    parts[:, :, :, 1:] /= 64
    means = np.stack(totals).mean(0) / 64
    result = {}
    for idx, k in enumerate(NAMES):
        row = summary(parts[idx])
        assert abs(means[idx] - (risk["mixture"] - risk[k])) < 1e-12
        assert abs(row["net"] - (risk["adaptive"] - risk[k])) < 1e-12
        row["panels"] = [summary(group) for group in np.split(parts[idx], 3)]
        result[k] = row
    primary = result["advantage_internal"]
    actions = primary["actions"]
    return {
        "run": 1959,
        "source": LOCK,
        "reference": REF,
        "development": True,
        "newTargets": 0,
        "histories": 384,
        "results": result,
        "predictionMet": abs(actions["defer"]["net"]) > abs(actions["earlier"]["net"])
        and primary["positive"] < 0.0005,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), allow_nan=False, sort_keys=True, indent=2))

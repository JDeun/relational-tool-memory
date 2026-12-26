"""R8922. Independent assignment bounds and strength-policy replay."""

import numpy as np
import rtm_repair_memodaystrength_data as data
import rtm_repair_memodaythin_data as thin
from rtm_repair_memodayonestate_verify import _check
from rtm_repair_memodayserve_verify import _percentile

eq = np.testing.assert_array_equal


def _minimum(costs):
    """Pure Python Hungarian algorithm for a square integral cost matrix."""
    n = len(costs)
    if not n or any(len(r) != n for r in costs):
        raise ValueError("Expected a nonempty square assignment")
    u, v = [0] * (n + 1), [0] * (n + 1)
    matched = [0] * (n + 1)
    for row in range(1, n + 1):
        # Column zero temporarily holds the unmatched row. Extend a tree
        # through matched columns until a free column ends the path.
        matched[0] = row
        col = 0
        visited = [False] * (n + 1)
        slack = [float("inf")] * (n + 1)
        parent = [0] * (n + 1)
        while matched[col]:
            visited[col] = True
            i = matched[col]
            next_col = 0
            for j in range(1, n + 1):
                if visited[j]:
                    continue
                reduced = costs[i - 1][j - 1] - u[i] - v[j]
                if reduced < slack[j]:
                    slack[j] = reduced
                    parent[j] = col
                if slack[j] < slack[next_col]:
                    next_col = j
            step = slack[next_col]
            for j in range(n + 1):
                if visited[j]:
                    u[matched[j]] += step
                    v[j] -= step
                else:
                    slack[j] -= step
            col = next_col
        while col:
            prev = parent[col]
            matched[col] = matched[prev]
            col = prev
    # A complete matching and feasible dual of the same value certify optimality.
    if sorted(matched[1:]) != list(range(1, n + 1)):
        raise AssertionError("Incomplete assignment")
    optimum = sum(costs[i - 1][j] for j, i in enumerate(matched[1:]))
    if optimum != sum(u[1:]) + sum(v[1:]) or any(
        u[i + 1] + v[j + 1] > value
        for i, row in enumerate(costs)
        for j, value in enumerate(row)
    ):
        raise AssertionError("Assignment dual certificate failed")
    return optimum


def bounds(hits, quota):
    """A row is one policy. Each action has exactly its quota of columns."""
    _check(hits, (len(hits), 3), "hits", codes=5)
    _check(quota, (3,), "quota", codes=len(hits) + 1)
    if quota.sum() != len(hits):
        raise ValueError("Quotas must allocate every policy")
    columns = [arm for arm, count in enumerate(quota.tolist()) for _ in range(count)]
    costs = [[row[k] for k in columns] for row in hits.tolist()]
    return _minimum(costs), -_minimum([[-v for v in row] for row in costs])


def _paired(values):
    # Values contain fixed full-panel mixture probabilities before resampling.
    diff = values[:, :1] - values[:, 1:]
    units = diff.reshape(2, 16, 2, 4).sum((0, 2))
    draws = np.random.default_rng(892001).integers(16, size=(4096, 16))
    weights = np.stack([np.bincount(row, minlength=16) for row in draws])
    samples = np.sort(weights @ units, axis=0) / 256
    interval = [[_percentile(row, q) for q in (0.025, 0.975)] for row in samples.T]
    return units.sum(0) / 256, np.array(interval)


def _totals(per_policy, action, quota):
    chosen = per_policy[np.arange(64), action]
    uniform = (per_policy @ quota) / 64
    return np.column_stack((chosen, per_policy, uniform))


def audit(pred, intervention, group, action, quota, matches, truth):
    """Check one backbone. The flip is relative to the recomputed original."""
    _check(pred, (7, 64, 4), "pred", codes=2)
    _check(intervention, (4, 64, 4), "intervention", codes=2)
    target = truth["target"]
    reports = truth["truth"]
    conflict = reports[..., 0] != reports[..., 1]
    eq(conflict.sum(1), 2)
    correct = pred[3:6].transpose(1, 0, 2) == target[:, None, :]
    counts = correct.sum(2)
    split = (correct & conflict[:, None, :]).sum(2)
    totals = _totals(counts, action, quota)
    hits = totals.sum(0)
    minimum, maximum = bounds(counts, quota)
    if not all(minimum <= hits[k] <= maximum for k in (0, 4)):
        raise AssertionError("Observed or uniform allocation outside feasible range")
    delta, ci = _paired(totals)
    observed, flipped = intervention[:2] == target
    gained = ~observed & flipped
    lost = observed & ~flipped
    return {
        "hits": hits,
        "conflict": _totals(split, action, quota).sum(0),
        "byGroup": np.stack([counts[group == i].sum(0) for i in range(3)]),
        "delta": delta,
        "ci": ci,
        "minimum": minimum,
        "maximum": maximum,
        "flip": np.array(
            [[gained[g].sum(), lost[g].sum()] for g in (~matches, matches)]
        ),
        "passed": ((delta * 256 >= 4) & (ci[:, 0] > 0)).all(),
    }


def report():
    ep, lock = thin.read(8914), thin.read(8917)
    truth = thin.labels()
    _check(ep["group"], (64,), "group", codes=3)
    _check(ep["choice"], (64,), "choice", codes=2)
    _check(truth["source"], (64,), "source", codes=2)
    _check(truth["truth"], (64, 4, 2), "reports", codes=2)
    _check(truth["target"], (64, 4), "target", codes=2)
    eq(truth["target"], truth["truth"][np.arange(64), :, truth["source"]])
    eq(np.sort(truth["truth"] @ [2, 1], axis=1), np.tile(np.arange(4), (64, 1)))
    group = ep["group"]
    action = np.where(group == 0, 0, 3 - group)
    quota = np.bincount(action, minlength=3)
    routes = data.read(8920)
    eq(routes["action"], action, err_msg="action")
    eq(routes["quota"], quota, err_msg="quota")
    matches = ep["choice"] == truth["source"]
    rows = [
        audit(
            lock["pred"][i],
            lock["intervention"][i],
            group,
            action,
            quota,
            matches,
            truth,
        )
        for i in (0, 1)
    ]
    checks = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    checks["sourceHits"] = np.bincount(group[matches], minlength=3)
    score = data.read(8921)
    for key, expected in checks.items():
        eq(score[key].shape, expected.shape, err_msg=key)
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(
                score[key], expected, rtol=1e-12, atol=1e-12, err_msg=key
            )
        else:
            eq(score[key], expected, err_msg=key)
    return {
        "run": 8922,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8914, 8917, 8920, 8921)],
        "layout": "Hungarian assignment with integral dual certificates and paired bilingual two-task resampling. Flip gains and losses compare against the recomputed original.",
    }, {
        "reproduced": np.ones(2, dtype=bool),
        **{k: checks[k] for k in ("minimum", "maximum", "passed")},
    }


if __name__ == "__main__":
    data.io.save(data.file(8922, "verify"), *report())

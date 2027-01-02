"""Recount weighted diagnostic policies solely from reply and decision tables."""

from collections import Counter, defaultdict


def _check(ok, field):
    if not ok:
        raise ValueError(f"invalid diagnostic {field}")


def _array(x, length=None):
    return type(x) is list and (len(x) == length if length is not None else bool(x))


def _strings(x, n):
    return _array(x, n) and all(type(s) is str for s in x)


def _validate(panel, trial):
    _check(isinstance(panel, dict) and isinstance(trial, dict), "objects")
    labels = panel.get("labels")
    _check(_array(labels) and all(_strings(pair, 2) for pair in labels), "labels")
    n = len(labels)
    weights = panel.get("weights")
    _check(
        _array(weights, n)
        and all(
            _array(row, n) and all(type(w) is int and w > 0 for w in row)
            for row in weights
        ),
        "weights",
    )
    first = panel.get("first")
    _check(_array(first) and all(_strings(x, n) for x in first), "first replies")
    second = panel.get("second")
    _check(_array(second, len(first)) and _array(second[0]), "second menu")
    q = len(second[0])
    _check(
        all(_array(menu, q) and all(_strings(x, n) for x in menu) for menu in second),
        "second replies",
    )
    rows, metrics = trial.get("rows"), trial.get("metrics")
    _check(
        isinstance(rows, dict)
        and isinstance(metrics, dict)
        and rows.keys() == metrics.keys()
        and {"oracle", "fixed"} <= rows.keys()
        and all(type(k) is str and k for k in rows),
        "methods",
    )
    for key, records in rows.items():
        _check(
            _array(records, n * n) and isinstance(metrics[key], dict), "record shape"
        )
        for row in records:
            _check(
                _array(row, 4) and all(type(k) is int for k in row), "decision tuple"
            )
            i, j, mask, pred = row
            _check(0 <= i < len(first) and 0 <= j < q, "action index")
            _check(0 < mask < 1 << n and 0 <= pred < n, "world index")


def _limits(first, second, labels, weights):
    """Optimize an independent policy for one known past world."""
    adaptive = fixed = 0
    for replies, menu in zip(first, second, strict=True):
        branches = defaultdict(list)
        for world, reply in enumerate(replies):
            branches[reply].append(world)
        totals = [0] * len(menu)
        best_tree = 0
        for worlds in branches.values():
            best_branch = 0
            for j, continuation in enumerate(menu):
                leaves = defaultdict(Counter)
                for now in worlds:
                    leaves[continuation[now]][labels[now]] += weights[now]
                score = sum(max(v.values()) for v in leaves.values())
                totals[j] += score
                best_branch = max(best_branch, score)
            best_tree += best_branch
        # A fixed pair commits to one j for all first replies, even though
        # its decoder still has access to both replies.
        fixed = max(fixed, max(totals))
        adaptive = max(adaptive, best_tree)
    return adaptive, fixed


def _recount(first, second, labels, weights, rows, fixed):
    totals = {"first": 0, "second": 0, "both": 0, "rejected": 0, "fixed": 0, "lost": 0}
    n = len(labels)
    for old, prior in enumerate(weights):
        i0, j0, _, _ = rows[old * n]
        branch, decision = {}, {}
        for now, mass in enumerate(prior):
            i, j, mask, pred = rows[old * n + now]
            _check(i == i0, "anticipating first action")
            _check(not fixed or j == j0, "adaptive fixed policy")
            a = first[i][now]
            b = second[i][j][now]
            _check(branch.setdefault(a, j) == j, "anticipating second action")
            _check(decision.setdefault((a, b), pred) == pred, "anticipating decision")
            compatible = sum(
                1 << w for w in range(n) if first[i][w] == a and second[i][j][w] == b
            )
            _check(mask == compatible and mask & (1 << pred), "survivors")
            actual, guess = labels[now], labels[pred]
            hit = guess == actual
            previously_right = labels[old] == actual
            totals["first"] += mass * (guess[0] == actual[0])
            totals["second"] += mass * (guess[1] == actual[1])
            totals["both"] += mass * hit
            totals["rejected"] += mass * (not mask & (1 << old))
            totals["fixed"] += mass * (hit and not previously_right)
            totals["lost"] += mass * (previously_right and not hit)
    return totals


def verify(panel, trial):
    """Certify recorded policies, all six counts and the two exact MAP optima."""
    _validate(panel, trial)
    first, second = panel["first"], panel["second"]
    labels = list(map(tuple, panel["labels"]))
    weights = panel["weights"]
    adaptive = fixed = 0
    for prior in weights:
        a, f = _limits(first, second, labels, prior)
        adaptive += a
        fixed += f
    count = 0
    for key, rows in trial["rows"].items():
        totals = _recount(first, second, labels, weights, rows, key == "fixed")
        for field, value in totals.items():
            reported = trial["metrics"][key].get(field)
            _check(type(reported) is int and reported == value, f"{key}.{field}")
        _check(totals["both"] <= adaptive, "adaptive ceiling")
        if key in ("oracle", "fixed"):
            _check(
                totals["both"] == (fixed if key == "fixed" else adaptive),
                f"{key} optimum",
            )
        count += len(rows)
    return {
        "methods": len(trial["rows"]),
        "rows": count,
        "oracle": adaptive,
        "fixed": fixed,
    }

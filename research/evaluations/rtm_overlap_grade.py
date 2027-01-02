"""Reconstruct weighted two-receiver scores and omit one prior state at a time."""

import json
import sys
from itertools import product
from pathlib import Path

PRIMARY = ("q06", "q17")
DIRECT = ("uniform", "stale", "marginal", "program", "linear", "late06", "late17")
METHODS = (
    "oracle",
    "fixed",
    *DIRECT,
    *PRIMARY,
    "erase06",
    "erase17",
    "reverse06",
    "reverse17",
    "external06",
    "external17",
)
METRICS = ("first", "second", "both")
STRATA = ("unchanged", "detached", "changed")


def _check(ok, label):
    if not ok:
        raise ValueError(f"Invalid overlap trial: {label}")


def _bits(x, n):
    return (
        type(x) is list
        and len(x) == n
        and all(type(i) is int and i in (0, 1) for i in x)
    )


def _stratum(old, now):
    if old == now:
        return "unchanged"
    previous, current = divmod(old, 8), divmod(now, 8)
    if any(a != 7 and b == 7 for a, b in zip(previous, current, strict=True)):
        return "detached"
    return "changed"


def _records(rows, catalog, states, fixed):
    _check(type(rows) is list and len(rows) == len(states) * 64, "row count")
    by_case = {}
    initial, follow, answer = {}, {}, {}
    for row in rows:
        _check(
            type(row) is list and len(row) == 7 and all(type(n) is int for n in row),
            "decision",
        )
        old, now, i, a, j, b, pred = row
        key = old, now
        _check(old in states and 0 <= now < 64 and key not in by_case, "case identity")
        _check(0 <= i < 14 and 0 <= j < 14 and i != j and 0 <= pred < 4, "range")
        hits = catalog[now]["hits"]
        _check(a == hits[i] and b == hits[j], "recorded observation")
        _check(initial.setdefault(old, i) == i, "anticipating first query")
        branch = (old, None if fixed else a)
        _check(follow.setdefault(branch, j) == j, "anticipating second query")
        _check(answer.setdefault((old, a, b), pred) == pred, "anticipating prediction")
        by_case[key] = (pred, i // 7 == j // 7)
    return by_case


def _contrast(left, right):
    diffs = [left[k] - right[k] for k in left]
    return {"gap": sum(diffs), "leave_min": sum(diffs) - max(diffs)}


def grade(catalog, panel):
    """One panel. Scores reference the observed answer pair, not the world ID."""
    _check(type(catalog) is list and len(catalog) == 64, "catalog size")
    labels = []
    for item in catalog:
        _check(_bits(item["hits"], 14) and _bits(item["labels"], 2), "catalog entries")
        a, b = item["labels"]
        labels.append(2 * a + b)
    weights = panel["mass"]
    _check(
        isinstance(weights, dict)
        and len(weights) == 16
        and set(weights) <= set(map(str, range(64))),
        "old states",
    )
    states = sorted(map(int, weights))
    for prior in weights.values():
        _check(
            type(prior) is list
            and len(prior) == 64
            and all(type(w) is int and w > 0 for w in prior),
            "mass",
        )
    _check(set(panel["rows"]) == set(METHODS), "method set")
    data = {
        k: _records(panel["rows"][k], catalog, states, k == "fixed") for k in METHODS
    }
    scores, totals = {}, {}
    for k, table in data.items():
        counts = dict.fromkeys(
            (*METRICS, "plain", "corrected", "lost", "same_receiver"), 0
        )
        strata = {s: {"mass": 0, "both": 0} for s in STRATA}
        vs = {ref: {"gain": 0, "loss": 0} for ref in ("uniform", "program")}
        blocks = {metric: dict.fromkeys(states, 0) for metric in METRICS}
        for old, now in product(states, range(64)):
            w = weights[str(old)][now]
            pred, shared = table[old, now]
            observed = labels[now]
            correct = pred == observed
            previous = labels[old] == observed
            hits = (pred // 2 == observed // 2, pred % 2 == observed % 2, correct)
            for metric, hit in zip(METRICS, hits, strict=True):
                counts[metric] += w * hit
                blocks[metric][old] += w * hit
            counts["plain"] += correct
            counts["corrected"] += w * (correct and not previous)
            counts["lost"] += w * (previous and not correct)
            counts["same_receiver"] += w * shared
            category = strata[_stratum(old, now)]
            category["mass"] += w
            category["both"] += w * correct
            for ref, value in vs.items():
                other = data[ref][old, now][0] == observed
                if other != correct:
                    value["gain" if correct else "loss"] += w
        scores[k] = {**counts, "strata": strata, "vs": vs}
        totals[k] = blocks
    comparisons = {
        k: {
            ref: {m: _contrast(totals[k][m], totals[ref][m]) for m in METRICS}
            for ref in (*DIRECT, "erase" + k[1:], "reverse" + k[1:])
        }
        for k in PRIMARY
    }
    passed = {
        k: all(
            v["gap"] > 0 and v["leave_min"] > 0
            for table in comparison.values()
            for v in table.values()
        )
        for k, comparison in comparisons.items()
    }
    return {
        "mass": sum(sum(w) for w in weights.values()),
        "rows": len(states) * 64,
        "methods": scores,
        "comparisons": comparisons,
        "pass": passed,
        "checks": panel["checks"],
    }


def summary(catalog, result):
    _check(set(result["panels"]) == {"A", "B"}, "panel keys")
    return {tag: grade(catalog[tag], result["panels"][tag]) for tag in ("A", "B")}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("expected catalog.json result.json")
    catalog, result = [json.loads(Path(f).read_bytes()) for f in sys.argv[1:]]
    print(
        json.dumps(
            summary(catalog, result),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )

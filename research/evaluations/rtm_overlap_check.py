"""Check overlap decisions, causal availability of replies, and exact scores."""

import json
import sys
from collections import Counter
from pathlib import Path

if __package__:
    from .rtm_overlap_bound import _prior
    from .rtm_overlap_bound import verify as calculate_bounds
else:
    from rtm_overlap_bound import _prior
    from rtm_overlap_bound import verify as calculate_bounds

_METRICS = ("first", "second", "both", "plain", "corrected", "lost")
_TWINS = {"external06": "q06", "external17": "q17"}


def _require(condition, field):
    if not condition:
        raise ValueError(f"invalid overlap audit {field}")


def _same_bound(given, actual):
    _require(type(given) is type(actual), "bound type")
    if type(actual) is dict:
        _require(given.keys() == actual.keys(), "bound keys")
        for key, value in actual.items():
            _same_bound(given[key], value)
    elif type(actual) is list:
        _require(len(given) == len(actual), "bound length")
        for a, b in zip(given, actual, strict=True):
            _same_bound(a, b)
    else:
        _require(given == actual, "bound value")


def _decode(catalog):
    hits = [row["hits"] for row in catalog]
    labels = [2 * row["labels"][0] + row["labels"][1] for row in catalog]
    # Bit k is set exactly when some compatible world has joint label k.
    feasible = {}
    for reply, label in zip(hits, labels, strict=True):
        for i, a in enumerate(reply):
            for j, b in enumerate(reply):
                if i != j:
                    key = i, a, j, b
                    feasible[key] = feasible.get(key, 0) | (1 << label)
    return hits, labels, feasible


def _replay(rows, decoded, priors, fixed):
    hits, labels, feasible = decoded
    _require(type(rows) is list and len(rows) == 64 * len(priors), "row count")
    indexed, first, second, predictions = {}, {}, {}, {}
    counts = dict.fromkeys(_METRICS, 0)
    per_old = Counter()
    for row in rows:
        _require(
            type(row) is list and len(row) == 7 and all(type(x) is int for x in row),
            "row shape",
        )
        old, now, i, a, j, b, pred = row
        key = old, now
        _require(
            old in priors and now in range(64) and key not in indexed, "world coverage"
        )
        _require(i in range(14) and j in range(14) and i != j, "probe indices")
        _require((a, b) == (hits[now][i], hits[now][j]), "observed replies")
        _require(first.setdefault(old, i) == i, "anticipating first probe")
        branch = (old, None if fixed else a)
        _require(
            second.setdefault(branch, j) == j, "anticipating or nonfixed second probe"
        )
        _require(
            predictions.setdefault((old, a, b), pred) == pred, "anticipating prediction"
        )
        _require(
            pred in range(4) and (1 << pred) & feasible[i, a, j, b],
            "impossible prediction",
        )
        indexed[key] = row
        weight = priors[old][now]
        label = labels[now]
        correct = pred == label
        previous = labels[old] == label
        counts["first"] += weight * ((pred >> 1) == (label >> 1))
        counts["second"] += weight * ((pred & 1) == (label & 1))
        counts["both"] += weight * correct
        counts["plain"] += correct
        counts["corrected"] += weight * (correct and not previous)
        counts["lost"] += weight * (previous and not correct)
        per_old[old] += weight * correct
    return indexed, counts, per_old


def _panel(tag, catalog, limits, panel, summary):
    _require(type(panel) is dict and type(summary) is dict, "panel")
    rows, methods = panel.get("rows"), summary.get("methods")
    _require(type(rows) is dict and type(methods) is dict, "methods")
    required = {"oracle", "fixed", *_TWINS, *_TWINS.values()}
    _require(
        required <= rows.keys() == methods.keys()
        and all(type(k) is str and k for k in rows),
        "method names",
    )
    decoded = _decode(catalog)
    priors = {int(old): _prior(tag, int(old)) for old in limits}
    twins = {}
    result = {"methods": len(rows), "rows": 0}
    for name, records in rows.items():
        indexed, counts, per_old = _replay(records, decoded, priors, name == "fixed")
        if name in _TWINS or name in _TWINS.values():
            twins[name] = indexed
        result["rows"] += len(indexed)
        _require(type(methods[name]) is dict, "method summary")
        for metric, count in counts.items():
            reported = methods[name].get(metric)
            _require(
                type(reported) is int and reported == count, f"{tag}.{name}.{metric}"
            )
        for old, achieved in per_old.items():
            fixed, adaptive = limits[str(old)][2:]
            _require(achieved <= adaptive, f"{tag}.{name} adaptive ceiling {old}")
            if name in ("oracle", "fixed"):
                expected = adaptive if name == "oracle" else fixed
                _require(achieved == expected, f"{tag}.{name} optimum {old}")
    for external, internal in _TWINS.items():
        _require(twins[external] == twins[internal], f"{tag}.{external} mismatch")
        result[external] = len(twins[external])
    return result


def verify(catalog, bound, result, summary):
    """Verify every panel and return counts. Methods are counted per panel."""
    expected = calculate_bounds(catalog)
    _same_bound(bound, expected)
    _require(type(result) is dict and type(summary) is dict, "objects")
    panels = result.get("panels")
    _require(
        type(panels) is dict
        and set(panels) == {"A", "B"}
        and {"A", "B"} <= summary.keys(),
        "panels",
    )
    audited = {
        tag: _panel(
            tag, catalog[tag], expected[tag]["per_old"], panels[tag], summary[tag]
        )
        for tag in ("A", "B")
    }
    totals = {k: sum(row[k] for row in audited.values()) for k in audited["A"]}
    return {"panels": audited, **totals}


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise ValueError("expected catalog.json bound.json result.json summary.json")
    audit = verify(*(json.loads(Path(path).read_bytes()) for path in sys.argv[1:]))
    print(json.dumps(audit, sort_keys=True, separators=(",", ":")))

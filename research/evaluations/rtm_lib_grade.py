"""Grade complete, tied candidate rankings and paired held-out projects."""

import base64
import json
import math
import struct
import sys
from pathlib import Path

METRICS = ("first", "second", "both")


def _require(condition, field):
    if not condition:
        raise ValueError(f"Invalid link trial: {field}")


def _names(names):
    _require(isinstance(names, list) and names, "empty method list")
    _require(all(isinstance(k, str) and k for k in names), "method names")
    _require(len(set(names)) == len(names), "duplicate method")
    return set(names)


def _ranks(event, names):
    # Use the best true score, then filter every simultaneous positive from negatives.
    n, pos, encoded = event["n"], event["pos"], event["ranks"]
    _require(type(n) is int and n > 0, "addition count")
    _require(isinstance(pos, list) and len(pos) <= n, "positive count")
    _require(all(type(i) is int and i >= 0 for i in pos), "candidate indices")
    positives = set(pos)
    _require(len(positives) == len(pos), "duplicate positive")
    _require(set(encoded) == names, "inconsistent ranked methods")
    ranks = {}
    size = None
    for key, payload in encoded.items():
        raw = base64.b64decode(payload, validate=True)
        _require(len(raw) % 2 == 0, "uint16 width")
        if size is None:
            size = len(raw) // 2
            _require(max(pos, default=-1) < size, "unknown candidate")
        _require(len(raw) == 2 * size, "different candidate dimensions")
        if not positives:
            ranks[key] = math.inf
            continue
        scores = struct.unpack(f"<{size}H", raw)
        best = max(scores[i] for i in positives)
        higher = sum(v > best for v in scores)
        tied = scores.count(best) - sum(scores[i] == best for i in positives)
        ranks[key] = 1 + higher + 0.5 * tied
    return ranks


def _compare(left, right):
    margins = [a - b for a, b in zip(left, right, strict=True)]
    gap = sum(margins)
    return {
        "gain": margins.count(1),
        "loss": margins.count(-1),
        "gap": gap,
        "leave_min": gap - max(margins),
    }


def _paired(series, threshold):
    flags = {}
    for key, pairs in series.items():
        first = [a <= threshold for a, _ in pairs]
        second = [b <= threshold for _, b in pairs]
        flags[key] = {
            "first": first,
            "second": second,
            "both": [a and b for a, b in zip(first, second, strict=True)],
        }
    counts = {k: {m: sum(v[m]) for m in METRICS} for k, v in flags.items()}
    comparisons = {
        k: {m: _compare(flags["inside"][m], v[m]) for m in METRICS}
        for k, v in flags.items()
        if k != "inside"
    }
    return {"methods": counts, "comparisons": comparisons}


def _mean(seq):
    return math.fsum(seq) / len(seq)


def _macro(left, right):
    diff = [a - b for a, b in zip(left, right, strict=True)]
    high = sum(d > 1e-12 for d in diff)
    low = sum(d < -1e-12 for d in diff)
    return {
        "gap": _mean(diff),
        "leave_min": (math.fsum(diff) - max(diff)) / (len(diff) - 1),
        "gain": high,
        "loss": low,
        "tie": len(diff) - high - low,
    }


def grade(raw):
    names = _names(raw["methods"])
    controls = _names(raw["controls"])
    _require("inside" in names and controls <= names - {"inside"}, "controls")
    projects = raw["projects"]
    ranks = {k: [] for k in names}
    pairs = {k: [] for k in names}
    macros = {k: [] for k in names}
    for project in projects:
        ticks = project["ticks"]
        _require(type(ticks) is int and ticks >= len(project["events"]), "ticks")
        _require(set(project["alerts"]) == names == set(project["false"]), "alerts")
        events = [_ranks(e, names) for e in project["events"]]
        for k in names:
            alerts = project["alerts"][k]
            false = project["false"][k]
            _require(
                type(alerts) is int
                and type(false) is int
                and 0 <= false <= alerts <= ticks
                and false <= ticks - len(events)
                and alerts - false <= len(events),
                "alert counts",
            )
            if not events:
                continue
            local = [e[k] for e in events]
            ranks[k].extend(local)
            macros[k].append(_mean([1 / r for r in local]))
            known = [r for r in local if math.isfinite(r)]
            if len(known) >= 2:
                pairs[k].append((known[0], known[1]))

    count = len(pairs["inside"])
    _require(
        count >= 2 and all(len(pairs[k]) == count for k in names), "paired projects"
    )
    paired = _paired(pairs, 1)
    methods = paired["methods"]
    for key in names:
        seq = ranks[key]
        methods[key].update(
            hit1=sum(r <= 1 for r in seq),
            hit5=sum(r <= 5 for r in seq),
            hit10=sum(r <= 10 for r in seq),
            mrr=_mean([1 / r for r in seq]),
            known_mrr=_mean([1 / r for r in seq if math.isfinite(r)]),
            macro=_mean(macros[key]),
            alerts=sum(p["alerts"][key] for p in projects),
            false=sum(p["false"][key] for p in projects),
        )
    passed = all(
        paired["comparisons"][k][m][field] > 0
        for k in controls
        for m in METRICS
        for field in ("gap", "leave_min")
    )
    return {
        "cohort": raw["cohort"],
        "pairs": count,
        **paired,
        "pass": passed,
        "diagnostics": {
            "at5": _paired(pairs, 5),
            "at10": _paired(pairs, 10),
            "macro": {k: _macro(macros["inside"], macros[k]) for k in controls},
        },
    }


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("expected A and B trial files")
    trials = [json.loads(Path(path).read_bytes()) for path in sys.argv[1:]]
    _require([t["cohort"] for t in trials] == ["A", "B"], "cohort order")
    _require(all(len(t["projects"]) == 24 for t in trials), "project count")
    _require(
        set(trials[0]["methods"]) == set(trials[1]["methods"])
        and set(trials[0]["controls"]) == set(trials[1]["controls"]),
        "method drift",
    )
    summaries = [grade(t) for t in trials]
    _require([s["pairs"] for s in summaries] == [18, 15], "cohort support")
    print(json.dumps(summaries, sort_keys=True, indent=2, allow_nan=False))

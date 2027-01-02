"""Independent, standard-library audit of anonymous dependency rankings."""

import base64
import json
import math
import struct
import sys
from pathlib import Path

_PAIR_KEYS = ("first", "second", "both")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _nat(x):
    return type(x) is int and x >= 0


def _mean(xs):
    return math.fsum(xs) / len(xs) if xs else 0.0


def _decode(encoded):
    _require(type(encoded) is str, "encoded ranking")
    buf = base64.b64decode(encoded, validate=True)
    _require(len(buf) % 2 == 0, "odd-length uint16 ranking")
    return [value for (value,) in struct.iter_unpack("<H", buf)]


def _twice_best(values, positive):
    """All positive candidates are filtered out of the competing pool.

    A maximal positive score minimizes the filtered rank. Zero represents
    an unreachable event, not an actual rank.
    """
    if not positive:
        return 0
    best = max(values[i] for i in positive)
    rank = 2
    for i, value in enumerate(values):
        if i not in positive:
            rank += (value >= best) + (value > best)
    return rank


def _event(event, keys):
    pos = event["pos"]
    n = event["n"]
    _require(_nat(n) and n > 0, "new dependency count")
    _require(type(pos) is list and all(_nat(i) for i in pos), "positive indices")
    positive = set(pos)
    _require(len(positive) == len(pos) <= n, "duplicate or excess positives")
    _require(set(event["ranks"]) == keys, "rank keys")
    lengths = set()
    result = {}
    for name in keys:
        values = _decode(event["ranks"][name])
        lengths.add(len(values))
        _require(max(positive, default=-1) < len(values), "candidate index")
        result[name] = _twice_best(values, positive)
    _require(len(lengths) == 1, "unequal candidate counts")
    return result


def _metrics(projects, ranks, pairs, name):
    def reciprocal(r):
        return 2 / r if r else 0.0

    flat = [r for project in ranks for r in project]
    first = {i for i, (a, _) in enumerate(pairs) if a == 2}
    second = {i for i, (_, b) in enumerate(pairs) if b == 2}
    successes = dict(zip(_PAIR_KEYS, (first, second, first & second), strict=True))
    metrics = {key: len(hit) for key, hit in successes.items()}
    for k in (1, 5, 10):
        metrics[f"hit{k}"] = sum(0 < r <= 2 * k for r in flat)
    metrics["mrr"] = _mean([reciprocal(r) for r in flat])
    metrics["known_mrr"] = _mean([reciprocal(r) for r in flat if r])
    metrics["macro"] = _mean(
        [_mean([reciprocal(r) for r in seq]) for seq in ranks if seq]
    )
    for key in ("alerts", "false"):
        metrics[key] = sum(p[key][name] for p in projects)
    return metrics, successes


def _contrast(a, b, count):
    wins, losses = a - b, b - a
    return {
        "gain": len(wins),
        "loss": len(losses),
        "gap": len(a) - len(b),
        "leave_min": min(len(a - {i}) - len(b - {i}) for i in range(count)),
    }


def recount(raw):
    names = raw["methods"]
    controls = raw["controls"]
    _require(type(names) is list and all(isinstance(k, str) for k in names), "methods")
    keys = set(names)
    _require(len(keys) == len(names) and "inside" in keys, "method identities")
    _require(
        type(controls) is list and 0 < len(controls) == len(set(controls)), "controls"
    )
    _require(set(controls) <= keys - {"inside"}, "unknown control")
    projects = raw["projects"]
    _require(type(projects) is list and len(projects) == 24, "project count")
    grouped = {key: [] for key in keys}
    paired = {key: [] for key in keys}
    for project in projects:
        ticks = project["ticks"]
        events = project["events"]
        _require(_nat(ticks) and type(events) is list and len(events) <= ticks, "ticks")
        _require(set(project["alerts"]) == set(project["false"]) == keys, "alert keys")
        rows = [_event(event, keys) for event in events]
        for key in keys:
            a, f = project["alerts"][key], project["false"][key]
            _require(_nat(a) and _nat(f) and f <= a <= ticks, "alert counts")
            seq = [row[key] for row in rows]
            grouped[key].append(seq)
            known = [r for r in seq if r]
            if len(known) >= 2:
                paired[key].append(known[:2])
    count = len(paired["inside"])
    _require(count > 0 and all(len(x) == count for x in paired.values()), "pair count")
    methods, sets, comparisons = {}, {}, {}
    for key in keys:
        methods[key], sets[key] = _metrics(projects, grouped[key], paired[key], key)
    for key in keys - {"inside"}:
        comparisons[key] = {
            metric: _contrast(sets["inside"][metric], sets[key][metric], count)
            for metric in _PAIR_KEYS
        }
    passed = all(
        min(score["gap"], score["leave_min"]) > 0
        for name in controls
        for score in comparisons[name].values()
    )
    return {
        "cohort": raw["cohort"],
        "pairs": count,
        "methods": methods,
        "comparisons": comparisons,
        "pass": passed,
    }


def _match(expected, observed, path):
    if isinstance(expected, dict):
        _require(type(observed) is dict and expected.keys() <= observed.keys(), path)
        return sum(_match(v, observed[k], f"{path}.{k}") for k, v in expected.items())
    if isinstance(expected, float):
        _require(
            type(observed) in (int, float) and abs(expected - observed) <= 1e-10, path
        )
    else:
        _require(type(expected) is type(observed) and expected == observed, path)
    return int(type(expected) in (int, float))


def verify(a, b, summary):
    _require(a["cohort"] == "A" and b["cohort"] == "B", "cohort order")
    _require(set(a["methods"]) == set(b["methods"]), "method drift")
    _require(set(a["controls"]) == set(b["controls"]), "control drift")
    _require(type(summary) is list and len(summary) == 2, "two summaries")
    checked = 0
    pairs, gates = [], []
    for raw, reported in zip((a, b), summary, strict=True):
        result = recount(raw)
        checked += _match(result, reported, raw["cohort"])
        pairs.append(result["pairs"])
        gates.append(result["pass"])
    _require(sorted(pairs) == [15, 18], "unexpected eligible counts")
    return {"passed": True, "checked_scores": checked, "pairs": pairs, "gates": gates}


def _unique(items):
    mapping = dict(items)
    _require(len(mapping) == len(items), "duplicate JSON key")
    return mapping


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("expected a.json b.json summary.json")
    files = [
        json.loads(Path(s).read_bytes(), object_pairs_hook=_unique)
        for s in sys.argv[1:]
    ]
    print(json.dumps(verify(*files), sort_keys=True))

"""Re-run both local tools and check a sealed pair of KV prediction archives."""

import json
import sys
from pathlib import Path

from rtm_kv_tools import cases, verify

PATHS = (
    "old",
    "full",
    "prefix",
    "nearest",
    "random",
    "delta",
    "linked",
    "removed",
    "reverse",
    "direct",
)
METRICS = ("related", "other", "both", "match")


def _require(ok):
    if not ok:
        raise ValueError("KV prediction ledger or score mismatch")


def _number(value, expected):
    _require(type(value) is int and value == expected)


def _check_row(row, case, repeat, i):
    _number(row["repeat"], repeat)
    _number(row["index"], i)
    _number(row["edit"], case["error"])
    _number(row["edit"], int(case["recorded"] != case["checked"]))
    pred = row["predictions"]
    _require(isinstance(pred, dict) and set(pred) == set(PATHS))
    order = case["order"]
    current = [case["checked"], case["history"][1]]
    _require(pred["direct"] == [current[j] for j in order] == case["target"])
    for name, answers in pred.items():
        _require(isinstance(answers, list) and len(answers) == 2)
        _require(all(type(v) is int and v in (0, 1) for v in answers))
        if not row["edit"] and name != "direct":
            _require(answers == pred["old"])
    return pred


def _check_repeat(rows, report, repeat):
    _number(report["repeat"], repeat)
    scores = report["scores"]
    _require(isinstance(scores, dict) and set(scores) == set(PATHS))
    worlds = cases(repeat)
    _require(len(worlds) == len(rows) == 16)
    ledgers = [
        _check_row(row, case, repeat, i)
        for i, (case, row) in enumerate(zip(worlds, rows, strict=True))
    ]
    edits = {i for i, case in enumerate(worlds) if case["error"]}
    population = set(range(len(rows)))
    _require(len(edits) == 8)
    for name in PATHS:
        related, other, match = set(), set(), set()
        for i, (case, pred) in enumerate(zip(worlds, ledgers, strict=True)):
            correct = verify(case, pred[name])
            expected = [g == y for g, y in zip(pred[name], case["target"], strict=True)]
            _require(correct == expected)
            if correct[case["order"].index(0)]:
                related.add(i)
            if correct[case["order"].index(1)]:
                other.add(i)
            if pred[name] == pred["full"]:
                match.add(i)
        sets = (related, other, related & other, match)
        for label, subset in (("all", population), ("edits", edits)):
            for metric, hits in zip(METRICS, sets, strict=True):
                _number(scores[name][label][metric], len(subset & hits))
    # Agreement is an experimental outcome. A correct report can describe a
    # failed prefix path, provided it counts each disagreement.
    return sum(p["prefix"] != p["full"] for p in ledgers)


def audit(raw06, raw17, summary):
    _require(isinstance(summary, dict) and set(summary) == {"06", "17"})
    result = {}
    for tag, raw in (("06", raw06), ("17", raw17)):
        _require(raw["tag"] == tag)
        rows = raw["rows"]
        _require(isinstance(rows, list) and len(rows) == 32)
        reports = summary[tag]
        _require(isinstance(reports, list) and len(reports) == 2)
        counts = [
            _check_repeat(rows[16 * r : 16 * (r + 1)], reports[r], r) for r in (0, 1)
        ]
        result[tag] = {"prefix_disagreements": counts, "prefix_match": not any(counts)}
    return result


def _unique(items):
    obj = dict(items)
    _require(len(obj) == len(items))
    return obj


if __name__ == "__main__":
    try:
        _require(len(sys.argv) == 4)
        records = [
            json.loads(Path(p).read_bytes(), object_pairs_hook=_unique)
            for p in sys.argv[1:]
        ]
        print(json.dumps(audit(*records), sort_keys=True))
    except (OSError, ValueError, TypeError, LookupError) as exc:
        raise SystemExit("Independent KV audit failed") from exc

"""Recount discrete switch outcomes from ranks alone, without the task tables."""

import json
import sys
from pathlib import Path

_KINDS = ("same", "cross", "placebo")
_CONTROLS = ("base", "full", "random", "late", "pre")
_METHODS = (*_CONTROLS, "natural", "swap", "reverse", "erase", "external", "direct")
_RANKS = ((0, 2, 3, 1), (1, 3, 2, 0))


def _require(ok, field):
    if not ok:
        raise ValueError(f"invalid switch result {field}")


def _check_counts(actual, expected, path):
    """Check field names and integer types as well as numerical equality."""
    _require(type(actual) is type(expected), path)
    if isinstance(expected, dict):
        _require(actual.keys() == expected.keys(), path)
        for name, value in expected.items():
            _check_counts(actual[name], value, f"{path}.{name}")
    elif isinstance(expected, list):
        _require(len(actual) == len(expected), path)
        for i, value in enumerate(expected):
            _check_counts(actual[i], value, f"{path}[{i}]")
    else:
        _require(actual == expected, path)


def _decode(pair):
    _require(
        type(pair) is list
        and len(pair) == 2
        and all(type(rank) is int and rank in range(4) for rank in pair),
        "rank pair",
    )
    return _RANKS[0][pair[0]], _RANKS[1][pair[1]]


def _index(panel):
    _require(type(panel) is dict and type(panel.get("rows")) is list, "panel")
    indexed = {k: {} for k in _KINDS}
    ordinary = {}
    for row in panel["rows"]:
        _require(type(row) is dict and row.get("kind") in _KINDS, "kind")
        g, s, a = key = row.get("group"), row.get("state"), row.get("axis")
        _require(
            all(type(x) is int for x in key)
            and g in range(4)
            and s in range(4)
            and a in range(2),
            "request",
        )
        bucket = indexed[row["kind"]]
        _require(key not in bucket, "repeated request")
        pred = row.get("pred")
        _require(type(pred) is dict and set(pred) == set(_METHODS), "methods")
        decoded = {m: _decode(pair) for m, pair in pred.items()}
        _require(decoded["external"] == decoded["swap"], "external prediction")
        base = decoded["base"]
        _require(ordinary.setdefault((g, s), base) == base, "base prediction")
        bucket[key] = decoded
    _require(all(len(rows) == 32 for rows in indexed.values()), "incomplete panel")
    return indexed, ordinary


def _recount(kind, rows, ordinary):
    """Use the high state bit for precision and the low bit for rounding."""
    targets = {}
    retained = {}
    eligible = []
    for key, pred in rows.items():
        g, s, a = key
        target = s if kind == "placebo" else s ^ (2 >> a)
        targets[key] = (target, target)
        retained[key] = 1 << a
        _require(pred["direct"] == targets[key], "direct prediction")
        _require(pred["natural"] == ordinary[g, target], "natural prediction")
        donor_group = g if kind == "same" else g ^ 1
        donor_state = s ^ (retained[key] if kind == "placebo" else 3)
        _require(pred["full"] == ordinary[donor_group, donor_state], "full prediction")
        if (
            kind != "placebo"
            and ordinary[g, s] == (s, s)
            and ordinary[g, target] == targets[key]
        ):
            eligible.append(key)

    counts, winners = {}, {}
    for method in _METHODS:
        answers = {k: pred[method] for k, pred in rows.items()}
        correct = {k for k in rows if answers[k] == targets[k]}
        winners[method] = correct
        counts[method] = {
            "first": sum(answers[k][0] == targets[k][0] for k in rows),
            "second": sum(answers[k][1] == targets[k][1] for k in rows),
            "both": len(correct),
            "p": sum(k[2] == 0 for k in correct),
            "r": sum(k[2] == 1 for k in correct),
            "retained": sum(
                all((state & retained[k]) == (k[1] & retained[k]) for state in pair)
                for k, pair in answers.items()
            ),
        }

    comparisons = {}
    swap = winners["swap"]
    for control in _CONTROLS:
        other = winners[control]
        wins, losses = swap - other, other - swap
        groups = [
            sum(k[0] == g for k in wins) - sum(k[0] == g for k in losses)
            for g in range(4)
        ]
        comparisons[control] = {
            "groups": groups,
            "gap": len(wins) - len(losses),
            "leave_min": min(sum(groups[:g] + groups[g + 1 :]) for g in range(4)),
        }
    result = {"n": len(rows), "methods": counts, "comparisons": comparisons}
    if kind == "placebo":
        result["same_as_base"] = sum(p["swap"] == p["base"] for p in rows.values())
    else:
        result["eligible"] = len(eligible)
        result["eligible_swap"] = len(swap.intersection(eligible))
    return result


def _passes(scores):
    if scores["placebo"]["same_as_base"] < 28:
        return False
    for kind in ("same", "cross"):
        swap = scores[kind]["methods"]["swap"]
        if swap["both"] < 24 or min(swap["p"], swap["r"]) < 10 or swap["retained"] < 28:
            return False
        for name in ("base", "full", "random"):
            gap = scores[kind]["comparisons"][name]
            if gap["gap"] <= 0 or gap["leave_min"] <= 0:
                return False
    return True


def verify(q06, q17, summary):
    """Validate all discrete scores. The gate is criterion 1 only."""
    _require(type(summary) is dict and set(summary) == {"06", "17"}, "summary")
    gate = {}
    total = 0
    for tag, trial in (("06", q06), ("17", q17)):
        _require(type(trial) is dict and trial.get("tag") == tag, "tag")
        panels = trial.get("panels")
        for data in (panels, summary[tag]):
            _require(type(data) is dict and set(data) == {"A", "B"}, "panels")
        gate[tag] = {}
        for name in ("A", "B"):
            indexed, ordinary = _index(panels[name])
            reported = summary[tag][name]
            _require(
                type(reported) is dict and set(reported) - {"checks"} == set(_KINDS),
                "summary panel",
            )
            scores = {}
            for kind, rows in indexed.items():
                scores[kind] = _recount(kind, rows, ordinary)
                _check_counts(reported[kind], scores[kind], f"{tag}.{name}.{kind}")
                total += len(rows)
            gate[tag][name] = _passes(scores)
        gate[tag]["both"] = gate[tag]["A"] and gate[tag]["B"]
    return {
        "rows": total,
        "predictions": total * len(_METHODS),
        "direct_correct": total,
        "external_equal": total,
        "gate": gate,
    }


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise ValueError("expected q06.json q17.json summary.json")
    result = verify(*(json.loads(Path(path).read_bytes()) for path in sys.argv[1:]))
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))

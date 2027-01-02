"""Grade in-state, transferred and placebo interventions by whole input group."""

import json
import sys
from itertools import product
from pathlib import Path

KINDS = ("same", "cross", "placebo")
AXES = ("p", "r")
METHODS = (
    "base",
    "full",
    "natural",
    "random",
    "swap",
    "reverse",
    "erase",
    "late",
    "external",
    "direct",
    "pre",
)
COMPARE = ("base", "full", "random", "late", "pre")


def _check(value, field):
    if not value:
        raise ValueError(f"Invalid switch trial: {field}")


def _shape(item, *sizes):
    if not sizes:
        return type(item) is str
    return (
        type(item) is list
        and len(item) == sizes[0]
        and all(_shape(row, *sizes[1:]) for row in item)
    )


def _states(group):
    for key, dims in (
        ("inputs", (4,)),
        ("observed", (4, 2)),
        ("choices", (2, 4)),
        ("answers", (4, 2)),
        ("edits", (4, 2, 2)),
    ):
        _check(_shape(group[key], *dims), key)
    result = []
    for slot, choices in enumerate(group["choices"]):
        reverse = {ans[slot]: i for i, ans in enumerate(group["answers"])}
        _check(len(reverse) == 4 and set(choices) == reverse.keys(), "state bijection")
        result.append(reverse)
    for state, axis in product(range(4), range(2)):
        other = state ^ (2 if axis == 0 else 1)
        _check(group["edits"][state][axis] == group["answers"][other], "axis change")
    return result


def _read(group, pred):
    _check(type(pred) is dict and set(pred) == set(METHODS), "methods")
    out = {}
    for name, pair in pred.items():
        _check(
            type(pair) is list
            and len(pair) == 2
            and all(type(i) is int and 0 <= i < 4 for i in pair),
            "prediction pair",
        )
        out[name] = [group["choices"][j][i] for j, i in enumerate(pair)]
    _check(out["external"] == out["swap"], "external equivalent")
    return out


def _grade_kind(groups, states, table, kind):
    methods = {
        name: dict.fromkeys(("first", "second", "both", "p", "r", "retained"), 0)
        for name in METHODS
    }
    gaps = {name: [0] * 4 for name in COMPARE}
    eligible = eligible_swap = same_as_base = 0
    for g, state, axis in product(range(4), range(4), range(2)):
        group = groups[g]
        predictions = table[g, state, axis, kind]
        ordinary = group["answers"][state]
        changed = group["edits"][state][axis]
        target = ordinary if kind == "placebo" else changed
        _check(predictions["direct"] == target, "direct prediction")
        retain_bit = 1 if axis == 0 else 2
        for name, pair in predictions.items():
            scores = methods[name]
            scores["first"] += pair[0] == target[0]
            scores["second"] += pair[1] == target[1]
            scores["both"] += pair == target
            scores[AXES[axis]] += pair == target
            scores["retained"] += all(
                ((states[g][j][answer] ^ state) & retain_bit) == 0
                for j, answer in enumerate(pair)
            )
        success = predictions["swap"] == target
        for name in COMPARE:
            gaps[name][g] += success - (predictions[name] == target)
        if kind == "placebo":
            same_as_base += predictions["swap"] == predictions["base"]
        elif predictions["base"] == ordinary and predictions["natural"] == changed:
            eligible += 1
            eligible_swap += success
    result = {
        "n": 32,
        "methods": methods,
        "comparisons": {
            name: {
                "groups": block,
                "gap": sum(block),
                "leave_min": sum(block) - max(block),
            }
            for name, block in gaps.items()
        },
    }
    if kind == "placebo":
        result["same_as_base"] = same_as_base
    else:
        result.update(eligible=eligible, eligible_swap=eligible_swap)
    return result


def grade(groups, panel):
    _check(type(groups) is list and len(groups) == 4, "group count")
    states = [_states(group) for group in groups]
    _check(type(panel["checks"]) is dict and type(panel["rows"]) is list, "panel")
    table = {}
    for row in panel["rows"]:
        key = row["group"], row["state"], row["axis"], row["kind"]
        _check(
            all(
                type(i) is int and 0 <= i < n
                for i, n in zip(key[:3], (4, 4, 2), strict=True)
            )
            and key[3] in KINDS,
            "row identity",
        )
        _check(key not in table, "duplicate decision")
        table[key] = _read(groups[key[0]], row["pred"])
    _check(len(table) == 96, "incomplete panel")
    return {
        "checks": panel["checks"],
        **{k: _grade_kind(groups, states, table, k) for k in KINDS},
    }


def summary(protocol, trials):
    result = {}
    for tag, trial in zip(("06", "17"), trials, strict=True):
        _check(trial["tag"] == tag and set(trial["panels"]) == {"A", "B"}, "trial tag")
        result[tag] = {k: grade(protocol[k], trial["panels"][k]) for k in ("A", "B")}
    return result


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("expected protocol.json q06.json q17.json")
    protocol, first, second = [json.loads(Path(f).read_bytes()) for f in sys.argv[1:]]
    print(
        json.dumps(
            summary(protocol, [first, second]),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )

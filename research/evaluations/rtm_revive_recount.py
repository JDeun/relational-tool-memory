"""Independent, standard-library recount of the two recurrence archives."""

import json
import sys
from pathlib import Path

ROWS, TICKS = 96, 16
N = ROWS * TICKS
KINDS = ("stay", "return", "partial", "novel")
METRICS = ("first", "second", "both")


def _require(ok, subject):
    if not ok:
        raise ValueError(f"Invalid recurrence archive: {subject}")


def _vector(seq, length, low, high):
    return (
        type(seq) is list
        and len(seq) == length
        and all(type(x) is int and low <= x <= high for x in seq)
    )


def _check(raw):
    _require(type(raw) is dict, "raw")
    _require([raw["rows"], raw["ticks"]] == [ROWS, TICKS], "dimensions")
    pred, acts, controls = raw["pred"], raw["actions"], raw["controls"]
    _require(
        type(pred) is dict
        and type(acts) is dict
        and "inside" in pred
        and set(pred) == set(acts),
        "methods",
    )
    _require(
        type(controls) is list
        and controls
        and len(set(controls)) == len(controls)
        and set(controls) <= set(pred) - {"inside"},
        "controls",
    )
    for key in pred:
        _require(_vector(pred[key], N, 0, 255), key)
        lo, hi = (-1, -1) if key == "blind" else (0, 3)
        _require(_vector(acts[key], N, lo, hi), key)
    answers, past, shift = raw["answers"], raw["past"], raw["shift"]
    _require(_vector(answers, N, 0, 255), "answers")
    _require(len(past) == N and all(_vector(h, 4, 0, 255) for h in past), "past")
    _require(len(shift) == N and all(type(v) is bool for v in shift), "shift")
    _require(len(raw["kind"]) == N and all(k in KINDS for k in raw["kind"]), "kind")
    for stream in range(ROWS):
        start = stream * TICKS
        _require(
            sum(shift[start : start + TICKS]) == 4 * (stream % 2), "shift schedule"
        )
        for i in range(start + 1, start + TICKS):
            _require(past[i] == past[i - 1][1:] + [answers[i - 1]], "feedback order")


def _counts():
    return {
        "n": 0,
        "first": 0,
        "second": 0,
        "both": 0,
        "wrong_restore": 0,
        "delays": {str(d): 0 for d in range(4)},
    }


def _method(raw, name):
    totals = {
        "overall": _counts(),
        "kind": {k: _counts() for k in KINDS},
        "shift": {k: _counts() for k in ("false", "true")},
        "actions": {str(j): 0 for j in range(-1, 4)},
    }
    hits = {k: set() for k in METRICS}
    values = raw["pred"][name]
    for i, (guess, answer) in enumerate(zip(values, raw["answers"], strict=True)):
        error = guess ^ answer
        match = (error < 16, error & 15 == 0, error == 0)
        success = [k for k, v in zip(METRICS, match, strict=True) if v]
        for key in success:
            hits[key].add(i)
        past = raw["past"][i]
        restored = guess != answer and guess != past[-1] and guess in past[:-1]
        totals["actions"][str(raw["actions"][name][i])] += 1
        # A window may cross kinds or edit flags, but may never cross streams.
        lag = None
        if i % TICKS < TICKS - 2:
            lag = next(
                (d for d in range(3) if values[i + d] == raw["answers"][i + d]), 3
            )
        for block in (
            totals["overall"],
            totals["kind"][raw["kind"][i]],
            totals["shift"]["true" if raw["shift"][i] else "false"],
        ):
            block["n"] += 1
            block["wrong_restore"] += int(restored)
            for k in success:
                block[k] += 1
            if lag is not None:
                block["delays"][str(lag)] += 1
    return totals, hits


def _pair(a, b):
    wins, losses = a - b, b - a
    # Remove the same full stream from both hit sets, then count again.
    smallest = N
    for t in range(0, N, TICKS):
        omitted = set(range(t, t + TICKS))
        smallest = min(smallest, len(wins - omitted) - len(losses - omitted))
    return {
        "gain": len(wins),
        "loss": len(losses),
        "gap": len(a) - len(b),
        "leave_min": smallest,
    }


def recount(raw):
    _check(raw)
    methods, hitsets, comparisons = {}, {}, {}
    for name in raw["pred"]:
        methods[name], hitsets[name] = _method(raw, name)
    for name in hitsets.keys() - {"inside"}:
        comparison = {k: _pair(hitsets["inside"][k], hitsets[name][k]) for k in METRICS}
        for field, change in (
            ("actions", "changed_actions"),
            ("pred", "changed_pairs"),
        ):
            comparison[change] = sum(
                x != y
                for x, y in zip(raw[field]["inside"], raw[field][name], strict=True)
            )
        comparisons[name] = comparison
    gate = all(
        min(comparisons[name][m]["gap"], comparisons[name][m]["leave_min"]) > 0
        for name in raw["controls"]
        for m in METRICS
    )
    return {
        "rows": ROWS,
        "ticks": TICKS,
        "controls": raw["controls"],
        "methods": methods,
        "comparisons": comparisons,
        "pass": gate,
    }


def _match(a, b, path):
    _require(type(a) is type(b), path)
    if isinstance(a, dict):
        _require(a.keys() == b.keys(), path)
        return sum(_match(v, b[k], f"{path}.{k}") for k, v in a.items())
    _require(a == b, path)
    return int(type(a) is int and path.split(".")[-1] not in ("rows", "ticks"))


def verify(trials, summary):
    _require(
        len(trials) == 2 and type(summary) is list and len(summary) == 2, "two trials"
    )
    a, b = trials
    _require(
        a["controls"] == b["controls"] and set(a["pred"]) == set(b["pred"]),
        "method drift",
    )
    _require(a["answers"] != b["answers"], "duplicate trials")
    counts = []
    gates = []
    checked = 0
    for i, (trial, expected) in enumerate(zip(trials, summary, strict=True)):
        observed = recount(trial)
        checked += _match(observed, expected, str(i))
        counts.append({k: observed["methods"]["inside"]["overall"][k] for k in METRICS})
        gates.append(observed["pass"])
    return {"passed": True, "checked_counts": checked, "counts": counts, "gates": gates}


def _unique(items):
    obj = dict(items)
    _require(len(obj) == len(items), "duplicate key")
    return obj


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("Expected two raw trials and one paired summary")
    a, b, summary = [
        json.loads(Path(path).read_bytes(), object_pairs_hook=_unique)
        for path in sys.argv[1:]
    ]
    print(json.dumps(verify([a, b], summary), sort_keys=True))

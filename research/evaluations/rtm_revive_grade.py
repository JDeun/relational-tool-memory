"""Grade probe decisions with paired comparisons at the whole-stream boundary."""

import json
import sys
from pathlib import Path

import numpy as np
from rtm_revive_audit import delays

ROWS = 96
TICKS = 16
N = ROWS * TICKS
KINDS = ("stay", "return", "partial", "novel")
METRICS = ("first", "second", "both")


def _vector(values, size, field):
    if type(values) is not list or len(values) != size:
        raise ValueError(f"invalid shape for {field}")
    return values


def _ids(values, field, low=0, high=255, size=N):
    data = _vector(values, size, field)
    if any(type(v) is not int or not low <= v <= high for v in data):
        raise ValueError(f"invalid integer in {field}")
    return data


def _validate(raw):
    if type(raw) is not dict:
        raise ValueError("expected trial object")
    for field, expected in (("rows", ROWS), ("ticks", TICKS)):
        if type(raw.get(field)) is not int or raw[field] != expected:
            raise ValueError(f"invalid {field}")
    pred, actions, controls = (raw.get(k) for k in ("pred", "actions", "controls"))
    if (
        type(pred) is not dict
        or type(actions) is not dict
        or "inside" not in pred
        or pred.keys() != actions.keys()
        or any(type(k) is not str or not k for k in pred)
    ):
        raise ValueError("inconsistent method names")
    if (
        type(controls) is not list
        or not controls
        or any(type(k) is not str or k == "inside" or k not in pred for k in controls)
        or len(set(controls)) != len(controls)
    ):
        raise ValueError("expected distinct comparison controls")
    for name in pred:
        _ids(pred[name], "pred")
        low, high = (-1, -1) if name == "blind" else (0, 3)
        _ids(actions[name], "actions", low, high)
    _ids(raw.get("answers"), "answers")
    for row in _vector(raw.get("past"), N, "past"):
        _ids(row, "past", size=4)
    if any(
        type(v) is not str or v not in KINDS
        for v in _vector(raw.get("kind"), N, "kind")
    ):
        raise ValueError("invalid recurrence type")
    if any(type(v) is not bool for v in _vector(raw.get("shift"), N, "shift")):
        raise ValueError("invalid shift flag")


def _hits(choices, answers):
    return {
        "first": choices // 16 == answers // 16,
        "second": choices % 16 == answers % 16,
        "both": choices == answers,
    }


def _method(choices, actions, hits, past, kind, shift):
    old = (choices[:, None] == past[:, :3]).any(axis=1)
    wrong = old & (choices != past[:, 3]) & ~hits["both"]
    # Compute delays before filtering by stratum. A window belongs to its start.
    lag = delays(hits["both"].reshape(ROWS, TICKS)).reshape(-1)

    def counts(mask):
        return {
            "n": int(mask.sum()),
            **{m: int((mask & hits[m]).sum()) for m in METRICS},
            "wrong_restore": int((mask & wrong).sum()),
            "delays": {str(i): int((mask & (lag == i)).sum()) for i in range(4)},
        }

    return {
        "overall": counts(np.ones(N, dtype=bool)),
        "kind": {k: counts(kind == k) for k in KINDS},
        "shift": {"false": counts(~shift), "true": counts(shift)},
        "actions": {str(i): int((actions == i).sum()) for i in range(-1, 4)},
    }


def _paired(a, b):
    diff = a.astype(np.int64) - b.astype(np.int64)
    stream_gaps = diff.reshape(ROWS, TICKS).sum(axis=1)
    gap = int(stream_gaps.sum())
    return {
        "gain": int((diff > 0).sum()),
        "loss": int((diff < 0).sum()),
        "gap": gap,
        "leave_min": gap - int(stream_gaps.max()),
    }


def grade(raw):
    _validate(raw)
    answers, past, kind, shift = (
        np.asarray(raw[k]) for k in ("answers", "past", "kind", "shift")
    )
    reference = np.asarray(raw["pred"]["inside"])
    probes = np.asarray(raw["actions"]["inside"])
    inside = _hits(reference, answers)
    methods, comparisons = {}, {}
    for name, values in raw["pred"].items():
        choices = np.asarray(values)
        actions = np.asarray(raw["actions"][name])
        hits = _hits(choices, answers)
        methods[name] = _method(choices, actions, hits, past, kind, shift)
        if name != "inside":
            comparisons[name] = {
                **{m: _paired(inside[m], hits[m]) for m in METRICS},
                "changed_actions": int((probes != actions).sum()),
                "changed_pairs": int((reference != choices).sum()),
            }
    passed = all(
        comparisons[name][metric][stat] > 0
        for name in raw["controls"]
        for metric in METRICS
        for stat in ("gap", "leave_min")
    )
    return {
        "rows": ROWS,
        "ticks": TICKS,
        "controls": list(raw["controls"]),
        "methods": methods,
        "comparisons": comparisons,
        "pass": passed,
    }


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("expected two trial files")
    results = [
        grade(json.loads(Path(f).read_text(encoding="utf-8"))) for f in sys.argv[1:]
    ]
    print(json.dumps(results, sort_keys=True, indent=2, allow_nan=False))

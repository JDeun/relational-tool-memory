"""Strict resource bounds after the primary 10-arm trial and parity checks."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_floor_check import enumerate_plans
from rtm_repair_memodaydory_floor_drift import drift

REG = "9dda1e326993fff8c9e3ccf5652253f60567a15d"
CANDIDATE = 2
DIRECT = (0, 3, 4, 7, 8)
METRICS = ("time", "peak", "extra")


def _validate(ns, peak, baseline):
    for a in (ns, peak, baseline):
        if (
            type(a) is not np.ndarray
            or a.shape != (3, 10, 8)
            or a.dtype != np.int64
            or (a <= 0).any()
        ):
            raise ValueError("Expected strictly positive integer trial counters")
    if (peak < baseline).any():
        raise ValueError("RSS below starting value")


def _active(mask):
    return [b for b in range(8) if mask & (1 << b)]


def _summary(allowed):
    masks = [int(x) for x in np.flatnonzero(allowed)]
    if not masks:
        return {"count": 0, "minSize": None, "minimum": [], "mandatory": None}
    must = 255
    size = min(mask.bit_count() for mask in masks)
    for mask in masks:
        must &= mask
    return {
        "count": len(masks),
        "minSize": size,
        "minimum": [_active(m) for m in masks if m.bit_count() == size],
        "mandatory": _active(must),
    }


def _difference(x, y):
    diff = [a - b for a, b in zip(x, y, strict=True)]
    wins = sum(d < 0 for d in diff)
    ties = diff.count(0)
    return {"delta": diff, "winTieLoss": [wins, ties, len(diff) - wins - ties]}


def _repeat(ns, peak, baseline, selected):
    # Python ints so totals, binding ties and one-unit margins are exact.
    extra = [
        [p - b for p, b in zip(high, low, strict=True)]
        for high, low in zip(peak, baseline, strict=True)
    ]
    rows = (ns, peak, extra)
    totals = ([sum(v) for v in ns], [max(v) for v in peak], [max(v) for v in extra])
    limits = [min(t[j] for j in DIRECT) for t in totals]
    comparison = {}
    for name, series, total, limit in zip(METRICS, rows, totals, limits, strict=True):
        comparison[name] = {
            "directLimit": limit,
            "binding": [j for j in DIRECT if total[j] == limit],
            "measured": total[CANDIDATE],
            "difference": total[CANDIDATE] - limit,
            "paired": {
                str(j): _difference(series[CANDIDATE], series[j]) for j in DIRECT
            },
        }
        if name != "time":
            comparison[name]["maxima"] = {
                str(j): [
                    {
                        "batch": i,
                        "start": baseline[j][i],
                        "peak": peak[j][i],
                        "extra": extra[j][i],
                    }
                    for i, v in enumerate(series[j])
                    if v == total[j]
                ]
                for j in (CANDIDATE, *DIRECT)
            }
    t, p, e = limits
    c = CANDIDATE
    target = max(0, totals[0][c] - t + 1)
    ceiling = [min(p - 1, b + e - 1) for b in baseline[c]]
    needed = [max(0, v - u) for v, u in zip(peak[c], ceiling, strict=True)]
    blocked = [i for i in range(8) if baseline[c][i] > ceiling[i]]

    # Check the inequalities directly. Each editable batch can reduce its
    # duration by at most duration-1. For RSS all violating batches must be
    # editable, and even then one cannot undercut an immutable floor.
    saving = selected.astype(object) @ np.array([v - 1 for v in ns[c]], dtype=object)
    ok_time = saving >= target
    ok_peak = (max(baseline[c]) < p) & selected[:, np.asarray(peak[c]) >= p].all(1)
    ok_extra = (e > 0) & selected[:, np.asarray(extra[c]) >= e].all(1)
    flags = np.stack([ok_time, ok_peak, ok_extra], axis=1)
    return flags, {
        "comparison": comparison,
        "minimumTimeSavingNs": target,
        "maximumPeakBytes": ceiling,
        "minimumPeakSavingBytes": needed,
        "immutableStartBlocks": blocked,
    }


def diagnose(ns, peak, baseline, order):
    _validate(ns, peak, baseline)
    sensitivity = drift(ns, order)
    selected = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(bool)
    reports = []
    flags = []
    for r in range(3):
        table, report = _repeat(
            ns[r].tolist(), peak[r].tolist(), baseline[r].tolist(), selected
        )
        reports.append(report)
        flags.append(table)
    all_trials = np.stack(flags, axis=1)
    if not np.array_equal(all_trials, enumerate_plans(ns, peak, baseline)):
        raise ArithmeticError("Disagreement with exhaustive replacement")
    joint = all_trials.all((1, 2))
    summary = {
        name: _summary(all_trials[:, :, j].all(1)) for j, name in enumerate(METRICS)
    }
    summary["joint"] = _summary(joint)
    return {
        "registration": REG,
        "candidate": CANDIDATE,
        "direct": list(DIRECT),
        "measuredPass": dict(zip(METRICS, all_trials[0].all(0).tolist(), strict=True)),
        "possibleChangingAtMostTwo": bool(joint[selected.sum(1) <= 2].any()),
        "subsets": summary,
        "repeats": reports,
        "orderSensitivity": sensitivity,
    }


def report(folder, seal):
    # The parity check revalidates the primary, independent and detail audits.
    from rtm_repair_memodaydory_recall_parity import report as parity

    saved = json.loads((folder / "parity.json").read_text())
    if saved != json.loads(json.dumps(parity(folder, seal), allow_nan=False)):
        raise ValueError("Unverified direction decomposition")
    raw = io.load(folder / "recall.json", seal)
    out = diagnose(*(raw[key] for key in ("ns", "peak", "baseline", "order")))
    scores = json.loads((folder / "scores.json").read_text())
    if any(scores[k] != v for k, v in out["measuredPass"].items()):
        raise ArithmeticError("Original resource tests changed")
    return {"seal": seal, **out}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("seal")
    args = parser.parse_args()
    print(json.dumps(report(args.folder, args.seal), sort_keys=True, allow_nan=False))

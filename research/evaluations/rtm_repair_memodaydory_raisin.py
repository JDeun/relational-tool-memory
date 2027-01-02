"""RAISIN. Grade frozen one-control trees under each group's hidden retention rate."""

import json
import sys
from fractions import Fraction
from pathlib import Path
from random import Random

import rtm_repair_memodaydory_almond as a
import rtm_repair_memodaydory_pistachio as p

SAMPLES = ("32", "512")
MODES = (*SAMPLES, "trust", "reset", "half")
SCALE = 32 * a.SCALE


def score(tree, old, rho):
    # A uniform redraw can coincide with the old device.
    redraw = Fraction(1 - rho, len(a.HYPS))
    _, joint, calls, _ = p.weighted(
        (redraw + rho * (h == old), p.integrate(tree, h, remaining=1)) for h in a.HYPS
    )
    joint = Fraction(joint, SCALE)
    calls = Fraction(calls, SCALE)
    return {"joint": joint, "calls": calls, "net": joint - calls / 64}


def average(rows):
    return {
        mode: {
            key: sum(row[mode][key] for row in rows) / len(rows)
            for key in ("joint", "calls", "net")
        }
        for mode in MODES
    }


def group_scores(entry, rho):
    devices = list(a.HYPS)
    Random(1778201 + entry["id"]).shuffle(devices)
    bundles = sorted(entry["bundles"], key=lambda bundle: bundle["index"])
    if [b["index"] for b in bundles] != list(range(len(devices))):
        raise ValueError("expected one bundle per historical device")
    return average(
        [
            {mode: score(bundle["models"][mode], old, rho) for mode in MODES}
            for bundle, old in zip(bundles, devices, strict=True)
        ]
    )


def format_scores(scores):
    return {
        mode: {key: str(value) for key, value in results.items()}
        for mode, results in scores.items()
    }


def report(entries, rates):
    entries = sorted(entries, key=lambda entry: entry["id"])
    if not entries or [entry["id"] for entry in entries] != list(range(len(rates))):
        raise ValueError("expected one entry per hidden retention rate")
    groups, scores = [], []
    errors = {n: Fraction() for n in SAMPLES}
    for entry, rho in zip(entries, rates, strict=True):
        group = group_scores(entry, rho)
        scores.append(group)
        diff = {}
        for n in SAMPLES:
            estimate = Fraction(entry["estimates"][n])
            if not 0 <= estimate <= 1:
                raise ValueError("expected clipped retention estimate")
            diff[n] = abs(estimate - rho)
            errors[n] += diff[n]
        groups.append(
            {
                "id": entry["id"],
                "rho": str(rho),
                "errors": {n: str(diff[n]) for n in SAMPLES},
                "scores": format_scores(group),
            }
        )
    return {
        "groups": groups,
        "aggregate": format_scores(average(scores)),
        "mae": {n: str(errors[n] / len(groups)) for n in SAMPLES},
    }


if __name__ == "__main__":
    from rtm_repair_memodaydory_peach import assignments

    entries = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(json.dumps(report(entries, assignments()), sort_keys=True))

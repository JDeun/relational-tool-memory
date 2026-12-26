"""Score the subset of archived readouts compared with an immutable reference."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_switch_contrast as trial
import rtm_repair_memodaydory_switch_study as study


def read(folder):
    path = folder / "predictions.json"
    if (folder / "outputs.sha256").read_text() != trial.job.io.sha(
        path
    ) + "  predictions.json\n":
        raise ValueError("Unexpected seal")
    doc = json.loads(path.read_text())
    bits = np.asarray(doc["bits"])
    if doc != trial.output(bits):
        raise ValueError("Unexpected forecast")
    return bits


def counts(panel, y):
    m = study.score(panel, y, tuple(k for k in panel if k != "positive"))
    study.scalar(panel, y, m)
    a = m["arms"]
    x = a["positive"]
    zero = a["zero"]
    exclude = [p - z for p, z in zip(x["omissions"], zero["omissions"], strict=True)]
    return {
        "metrics": m,
        "directionalGain": bool(x["hits"] > zero["hits"] and min(exclude) > 0),
        "baselineOmissions": exclude,
        "sameAsFolded": bool(np.array_equal(panel["positive"], panel["folded"])),
    }


def public(folder):
    bits = read(folder)
    old = folder.parent / trial.SOURCE
    source, seals = study.read(old)
    if seals["trace.json"] != trial.FROZEN:
        raise ValueError("Wrong original record")
    all_prev = study.armset(old, source)
    panel = {k: bits[:, i].reshape(8, 6, 2, 2) for i, k in enumerate(trial.DIRECTIONS)}
    if not np.array_equal(panel["zero"], all_prev["zero"]):
        raise ArithmeticError("Mismatched original scores")
    panel.update(
        {
            "previous_" + k: v
            for k, v in all_prev.items()
            if k not in ("edited", "withdrawn", "restored")
        }
    )
    y = study.labels(folder.parent)
    return {
        "registration": trial.REGISTER,
        "trainingOnly": True,
        "adoption": False,
        "observations": int(y.size),
        **counts(panel, y),
    }


def diagnose(x):
    active = x[:, 0]

    def delta(k):
        return x[:, trial.DIRECTIONS.index(k)]

    base = delta("zero")
    if (base == 0).any():
        raise ValueError("Ratio undefined for original zero scores")

    def stats(v):
        return np.quantile(np.abs(v), [0.0, 0.5, 0.95, 1.0]).tolist()

    ratio = abs(active / base)
    errors = abs(delta("folded") - active)
    return {
        "magnitude": stats(active),
        "ratio": stats(ratio),
        "marginReached": int((ratio >= 1).sum()),
        "foldedError": stats(errors),
        "fragile": int((abs(active) <= errors).sum()),
        "layer13Error": stats(active - delta("layer13")),
        "zeroEffects": int((active == 0).sum()),
        "allOriginalDirectionMatches": bool(
            np.array_equal((base + active) > 0, base > 0)
        ),
    }


def audit(folder):
    x = trial.load(folder.parent)
    if not np.array_equal(x > 0, read(folder)):
        raise ArithmeticError("Replay discrepancy")
    return {**public(folder), "diagnostics": diagnose(x)}


if __name__ == "__main__":
    mode, directory = sys.argv[1:]
    print(
        json.dumps(
            {"public": public, "audit": audit}[mode](Path(directory)),
            allow_nan=False,
            sort_keys=True,
        )
    )

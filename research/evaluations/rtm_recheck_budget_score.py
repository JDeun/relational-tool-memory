"""R921. Reveal outcomes after locking choices. Evaluate every policy at its own budget."""

import argparse
from pathlib import Path

import numpy as np
import rtm_cause_recheck_score as check
import rtm_recheck_budget_policy as policy
import torch

b, trial, ROOT = policy.b, policy.trial, policy.ROOT
PANELS = check.phases.IDS


def replay(source, lock):
    key, rows, x, train = policy.load(source)
    doc = b.fresh.read(lock)
    assert doc["run"] == 921 and doc["inputs"] == key
    assert doc["pairs"] == list(map(list, policy.PAIRS)) and doc["nodes"] == list(
        map(list, policy.NODES)
    )
    choices, meta = policy.controls(rows, x, train)
    assert doc["training"] == meta and doc["choice"] == {
        k: v.tolist() for k, v in choices.items()
    }
    return rows[128:], choices, trial.digest(doc)


def results(rows, choices):
    t, y, phase, novel, ids = policy.budget.audit.load()
    ref = b.fresh.read(ROOT / "rtm-autoresearch-911-inputs.json.gz")
    assert ref["heldIDs"] == ids
    all_pairs = np.array([r["p"] for r in rows])
    assert all_pairs.shape == (384, 28, 64) and np.isfinite(all_pairs).all()
    assert 0 <= all_pairs.min() <= all_pairs.max() <= 1
    losses = (all_pairs - y.reshape(384, 1, 64)) ** 2
    errors = {
        k: ((np.array([r[k] for r in rows]).reshape(y.shape) - y) ** 2)
        for k in ("none", "all")
    }
    errors["random"] = losses.mean(1).reshape(y.shape)
    pairs = np.asarray(policy.PAIRS)
    when = np.array([r["steps"] for r in rows])
    counts = {}
    for name, idx in choices.items():
        assert idx.shape == (384,) and np.isin(idx, np.arange(len(pairs))).all()
        errors[name] = losses[np.arange(384), idx].reshape(y.shape)
        checked = np.take_along_axis(when, pairs[idx], -1)
        assert (checked[:, 1] > checked[:, 0]).all()
        counts[name] = {
            "ordinal": np.bincount(pairs[idx].ravel(), minlength=8).tolist(),
            "meanStep": checked.mean(0).tolist(),
            "pairs": np.bincount(idx, minlength=28).tolist(),
        }
    return errors, counts, t, novel, phase


def compare(errors, k, reference, novel, t, phase):
    base = errors[reference]
    candidate = errors[k]
    diff = base - candidate
    rows = {}
    for i, label in enumerate(PANELS):
        row = check.compare(diff[i])
        row.update(
            novel=float(diff[i, novel[i]].mean()),
            matched=float(diff[i, t[i]].mean()),
            unmatched=float(diff[i, ~t[i]].mean()),
        )
        rows[label] = row
    return {
        "panels": rows,
        "phases": {
            v: float(diff[phase == j].mean()) for j, v in enumerate(check.phases.NAMES)
        },
    }


def report(source, lock):
    rows, choices, key = replay(source, lock)
    errors, counts, t, novel, phase = results(rows, choices)
    scores = {
        name: {k: float(value[i].mean()) for k, value in errors.items()}
        for i, name in enumerate(PANELS)
    }
    gains = {
        k: compare(errors, "value", k, novel, t, phase) for k in errors if k != "value"
    }
    vs_random = gains["random"]["panels"]
    return {
        "run": 921,
        "choices": key,
        "newTargets": 0,
        "heldTargets": 24576,
        "checksPerEnvironment": 2,
        "brier": scores,
        "selection": counts,
        "valueGains": gains,
        "pass": all(
            row["gain"] >= 0.0005 and row["pass"] and row["novel"] >= 0
            for row in vs_random.values()
        )
        and all(
            row["value"] < row[k]
            for row in scores.values()
            for k in choices
            if k != "value"
        ),
        "withinEight": all(
            row["value"] - row["all"] <= 0.0005 for row in scores.values()
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    b.decoder.print_report(report(args.input, args.lock))

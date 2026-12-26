"""R1645. Score histories with fixed synthetic corruption schedules."""

import sys

import numpy as np
import rtm_carry_reversals as trial
import torch

source = trial.source
prev = source.prev
b = trial.trial.b


def report(lock):
    assert b.decoder.sha256_file(trial.PATH) == lock
    with np.load(trial.PATH, allow_pickle=False) as f:
        assert (
            tuple(f["cases"]) == trial.CASES
            and tuple(f["arms"]) == trial.ARMS
            and str(f["source"]) == source.LOCK
        )
        preds = f["predictions"].reshape(4, 6, 3, 128, 64)
        trust = f["flipProbability"]
        steps = f["steps"].reshape(3, 128, 8)
    _, checks = prev.source.load()
    np.testing.assert_array_equal(steps.ravel(), np.nonzero(checks)[2])
    _, _, t, y, phase, novel = prev.source.direct.load()
    idx = np.arange(64)
    masks = {
        "all": np.ones_like(checks),
        "check": checks,
        "other": ~checks,
        "during": (idx >= steps[..., 2:3]) & (idx < steps[..., 5:6]),
        "after": idx >= steps[..., 5:6],
        "novel": np.broadcast_to(novel[..., None], y.shape),
    }
    for j, name in enumerate(("change", "fault", "returnedRule", "returnedFault"), 1):
        masks[name] = (phase == j) & t[..., None]
    draws = prev.paired.draws()
    rows = {}
    for i, case in enumerate(trial.CASES):
        loss = (preds[i] - y) ** 2
        effects = {
            name: {
                k: prev.paired.estimate(d - loss[4], draws, m) for k, m in masks.items()
            }
            for name, d in zip(trial.ARMS, loss, strict=True)
            if name != "interval"
        }
        rows[case] = {
            "brier": dict(zip(trial.ARMS, loss.mean((1, 2, 3)).tolist(), strict=True)),
            "flipProbability": trust[i].mean(0).tolist(),
            "flipBrier": float(((trust[i] - trial.FLIPS[i]) ** 2).mean()),
            "effects": effects,
        }
    burst = rows["burst"]["effects"]
    gates = {
        "accept": burst["accept"]["all"]["bounds"][0] > 0,
        "soften": burst["soften"]["all"]["mean"] > 0,
        "ignore": burst["ignore"]["all"]["mean"] > 0,
        "recovery": burst["ignore"]["after"]["mean"] > 0,
        "original": rows["original"]["effects"]["accept"]["all"]["mean"] >= -0.0005,
    }
    return {
        "run": 1645,
        "source": lock,
        "rows": rows,
        "gates": gates,
        "pass": all(gates.values()),
        "newTargets": 0,
        "heldTargets": y.size,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report(sys.argv[1]))

"""R1647. Compare diagnostic probes with equal budgets and paired delivery schedules."""

import sys

import numpy as np
import rtm_carry_diagnostic as trial
import torch

rev = trial.rev
prev = rev.source.prev
paired = prev.paired
b = trial.trial.b


def load(lock):
    assert b.decoder.sha256_file(trial.PATH) == lock
    with np.load(trial.PATH, allow_pickle=False) as f:
        assert (
            str(f["source"]) == trial.LOCK
            and tuple(f["cases"]) == rev.CASES
            and tuple(f["policies"]) == trial.POLICIES
        )
        pred = f["predictions"].reshape(4, 4, 3, 128, 64)
        info = f["details"].reshape(4, 4, 3, 128, 8, 4)
    assert b.decoder.sha256_file(rev.PATH) == trial.LOCK
    with np.load(rev.PATH, allow_pickle=False) as f:
        lines = f["predictions"].reshape(4, 6, 3, 128, 64)
        steps = f["steps"].reshape(3, 128, 8)
    assert np.all(info[:, 2, ..., 0] == 0)
    return pred, info, lines, steps


def report(lock):
    pred, info, old, steps = load(lock)
    _, _, t, y, phase, novel = prev.source.direct.load()
    _, checks = prev.source.load()
    np.testing.assert_array_equal(np.nonzero(checks)[-1], steps.ravel())
    w = paired.draws()
    idx = np.arange(64)
    masks = {
        "all": np.ones_like(checks),
        "check": checks,
        "other": ~checks,
        "during": (idx >= steps[..., 2:3]) & (idx < steps[..., 5:6]),
        "after": idx >= steps[..., 5:6],
        "novel": np.broadcast_to(novel[..., None], y.shape),
    }
    for i, k in enumerate(("change", "fault", "returnedRule", "returnedFault"), 1):
        masks[k] = (phase == i) & t[..., None]

    def summarize(delta):
        return {k: paired.estimate(delta, w, mask) for k, mask in masks.items()}

    losses = (pred - y) ** 2
    risk = (info[..., 1] - rev.FLIPS[:, None, None, None, :]) ** 2
    flip_all = np.ones_like(steps, bool)
    window = flip_all & (rev.J >= 2) & (rev.J <= 4)
    rows = {}
    for i, name in enumerate(rev.CASES):
        loss = losses[i]
        flip = risk[i]
        compared = {
            k: summarize(loss[j] - loss[3]) for j, k in enumerate(trial.POLICIES[:3])
        }
        for j, k in ((2, "ignore"), (4, "previous")):
            compared[k] = summarize((old[i, j] - y) ** 2 - loss[3])
        rows[name] = {
            "brier": dict(
                zip(trial.POLICIES, loss.mean((1, 2, 3)).tolist(), strict=True)
            ),
            "flipBrier": dict(
                zip(trial.POLICIES, flip.mean((1, 2, 3)).tolist(), strict=True)
            ),
            "flipGain": paired.estimate(flip[1] - flip[3], w, flip_all),
            "flipDuring": paired.estimate(flip[1] - flip[3], w, window),
            "repeatCounts": (info[i, ..., 0] == 0).sum((1, 2, 3)).tolist(),
            "choicesChanged": int((info[i, 1, ..., 0] != info[i, 3, ..., 0]).sum()),
            "jointVs": compared,
            "priorOnly": summarize((old[i, 4] - y) ** 2 - loss[0]),
        }
    # Average all four interventions inside each history before resampling.
    pooled = {
        k: summarize((losses[:, j] - losses[:, 3]).mean(0))
        for j, k in enumerate(trial.POLICIES[:3])
    }
    burst = rows["burst"]
    gates = {
        "during": burst["jointVs"]["tool"]["during"]["mean"] > 0,
        "flip": burst["flipDuring"]["mean"] > 0,
        "after": burst["jointVs"]["ignore"]["after"]["mean"] > 0,
        "original": rows["original"]["jointVs"]["tool"]["all"]["mean"] >= -0.0005,
        "fixed": pooled["fixed"]["all"]["bounds"][0] > 0,
    }
    return {
        "run": 1647,
        "source": lock,
        "rows": rows,
        "pooled": pooled,
        "gates": gates,
        "pass": all(gates.values()),
        "newTargets": 0,
        "heldTargets": y.size,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report(sys.argv[1]))

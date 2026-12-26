"""R1602. Paired differences in loss, with randomizations treated as controls."""

import numpy as np
import rtm_carry_permutation as trial
import torch

LOCK = "e9f055b4e9090be0cc3cef5f4ee09e2f800424f517db698c77dc799c352cd28d"
paired = trial.score.paired


def summary(loss):
    avg = loss.reshape(len(loss), -1).mean(-1)
    diff = avg[3:] - avg[0]
    return {
        "brier": dict(zip(trial.NAMES, avg.tolist(), strict=True)),
        "betterThan": int((diff > 0).sum()),
        "ties": int((diff == 0).sum()),
        "rankAmongRandomizedAndActual": int(1 + (diff < 0).sum()),
        "gainVsUniform": float(avg[2] - avg[0]),
        "gainVsShuffle": float(diff.mean()),
    }


def report():
    assert trial.b.decoder.sha256_file(trial.PATH) == LOCK
    with np.load(trial.PATH, allow_pickle=False) as doc:
        assert (
            doc["names"].tolist() == list(trial.NAMES)
            and str(doc["parent"]) == trial.score.LOCK
        )
        p = doc["predictions"]
    _, _, _, y, phase, _ = trial.score.direct.load()
    assert p.shape == (34, *y.shape) and 0 <= p.min() <= p.max() <= 1
    loss = (p - y) ** 2
    draws = paired.draws()
    masks = {
        "all": np.ones_like(y, dtype=bool),
        "stable": phase == 0,
        "changed": phase == 1,
        "fault": phase == 2,
        "returned": phase >= 3,
    }
    estimate = {
        k: {s: paired.estimate(z - loss[0], draws, mask) for s, mask in masks.items()}
        for k, z in (
            ("uniform", loss[2]),
            ("shuffled", loss[3:].mean(0)),
            ("detection", loss[1]),
        )
    }
    panels = {
        k: summary(loss[:, j]) for j, k in enumerate(trial.score.direct.phases.IDS)
    }
    overall = summary(loss)
    assert abs(estimate["shuffled"]["all"]["mean"] - overall["gainVsShuffle"]) < 1e-12
    return {
        "run": 1602,
        "source": LOCK,
        "heldTargets": y.size,
        "newTargets": 0,
        "overall": overall,
        "panels": panels,
        "paired": estimate,
        "predictionMet": bool(
            sum(r["gainVsUniform"] > 0 for r in panels.values()) >= 2
            and overall["betterThan"] >= 28
        ),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    trial.b.decoder.print_report(report())

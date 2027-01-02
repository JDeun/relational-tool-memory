"""R1080. Compare joint conditioning with replacing a value and with each ablation."""

import json

import numpy as np
import rtm_age_condition as study
import rtm_age_interactions as inference
import torch

old = study.previous
LOCK = "d8eca62becec1acd85a871c29bde77b6e9b03ca8beebe5833ab07abe03dc1258"


def report():
    doc = study.b.fresh.read(study.PATH)
    assert study.digest(doc) == LOCK and doc["source"] == old.LOCK
    ref, corrected, diff, plans, _ = old.load()
    prior = json.loads((study.root / "rtm-autoresearch-1078-confirm.json").read_bytes())
    assert prior["forecasts"] == old.LOCK
    estimates = {k: np.asarray(v) for k, v in doc["predictions"].items()}
    chosen = plans["immediate"][0].argmax(1)
    changed = diff[np.arange(len(diff)), chosen]
    np.testing.assert_array_equal(
        np.where(changed[:, None], estimates["differentOnly"], estimates["sameOnly"]),
        estimates["both"],
    )
    targets = study.full.score.controls()
    panels = {}
    for k, (none, _, gains, phase) in old.deltas(
        ref, corrected, plans, targets=targets
    ).items():
        paired = k == "pairs"
        sl = slice(128) if paired else slice(128, None)
        truth = targets[k][1]
        zero = old.arrange(none, paired)
        losses = {name: old.arrange(none - v, paired) for name, v in gains.items()}
        for name, v in losses.items():
            assert abs(float(v.mean()) - prior["panels"][k]["brier"][name]) < 1e-12
        losses.update(
            {
                name: (old.arrange(v[sl], paired) - truth) ** 2
                for name, v in estimates.items()
            }
        )
        gain = zero - losses["both"]
        np.testing.assert_allclose(
            gain,
            (zero - losses["sameOnly"]) + (zero - losses["differentOnly"]),
            rtol=0,
            atol=1e-12,
        )
        comparisons = {}
        for name, v in losses.items():
            if name == "both":
                continue
            r = inference.compare(v - losses["both"], paired)
            r["pass"] = bool(
                r["gain"] >= 0.0005 and r["bounds"][0] > 0 and min(r["families"]) >= 0
            )
            comparisons[name] = r
        moves = np.abs(estimates["both"][sl] - ref[sl]) > 1e-12
        panels[k] = {
            "vs": comparisons,
            "brier": {name: float(loss.mean()) for name, loss in losses.items()},
            "movesSame": int(moves[~changed[sl]].sum()),
            "movesDifferent": int(moves[changed[sl]].sum()),
            "gainVsNone": {
                name: float((zero - loss).mean()) for name, loss in losses.items()
            },
            "phases": [float(gain[phase == i].mean()) for i in range(5)],
            "pass": all(r["pass"] for r in comparisons.values()),
        }
    return {
        "run": 1080,
        "forecasts": LOCK,
        "heldTargets": 12288,
        "newTargets": 0,
        "panels": panels,
        "pass": all(v["pass"] for v in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    study.b.decoder.print_report(report())

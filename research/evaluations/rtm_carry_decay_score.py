"""R1608. Compare observation-dependent decay to lag, constant decay and direct readers."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_decay as study
import torch

LOCK = "a3a7ddb5c43ad47099d591a1a0959f8a0d1a77e194907b1b07906ec479d9a2d3"
internal, score, b = study.internal, study.score, study.b
direct = internal.direct


def report(folder):
    doc = b.fresh.read(study.PATH)
    assert study.timing.digest(doc) == LOCK and study.prepare(folder) == doc
    prior = internal.root / "rtm-autoresearch-1595-activity.json"
    assert b.decoder.sha256_file(prior) == score.diagnostic.LOCK
    old = json.loads(prior.read_bytes())
    ref = b.fresh.read(score.study.PATH)
    assert study.timing.digest(ref) == score.LOCK
    _, x, t, y, phase, novel = direct.load()
    _, base = study.timed.inputs()
    draws = score.paired.draws()
    masks = {
        "all": np.ones_like(y, dtype=bool),
        "active": np.isin(phase, [1, 2]),
        "stable": phase == 0,
        "change": phase == 1,
        "fault": phase == 2,
        "returned": phase >= 3,
    }
    outputs = {
        m: {k: np.asarray(z) for k, z in row["outputs"].items()}
        for m, row in doc["models"].items()
    }
    losses = {
        m: {k: (p - y) ** 2 for k, p in pred.items()} for m, pred in outputs.items()
    }
    rows = {}
    for m in internal.MODELS:
        extra = internal.controls(m, old, ref["models"], y, base)
        for name in (m, "linear", "bilinear"):
            for k, v in losses[name].items():
                if (name, k) != (m, "observed"):
                    extra["decay_" + name + "_" + k] = v.mean((1, 2))
        assert len(extra) == 247
        row = direct.compare(
            outputs[m]["observed"],
            base,
            y,
            t,
            phase,
            novel,
            extra,
            original=x[..., 1].sum(-1),
        )
        for panel in row["panels"].values():
            panel["best"] = min(panel["margins"], key=panel["margins"].get)
        loss = losses[m]["observed"]
        comparisons = {k: v - loss for k, v in losses[m].items() if k != "observed"}
        comparisons["removed"] = (base - y) ** 2 - loss
        for name in ("linear", "bilinear"):
            comparisons[name] = losses[name]["observed"] - loss
            comparisons["increment_" + name] = comparisons["full"] - (
                losses[name]["full"] - losses[name]["observed"]
            )
        paired = {
            k: {s: score.paired.estimate(z, draws, mask) for s, mask in masks.items()}
            for k, z in comparisons.items()
        }
        met = (
            all(paired[k]["active"]["mean"] > 0 for k in ("constant", "lag"))
            and paired["full"]["stable"]["mean"] > 0
        )
        rows[m] = row | {"paired": paired, "met": met, "controls": len(extra)}
    return {
        "run": 1608,
        "forecasts": LOCK,
        "models": rows,
        "heldTargets": y.size,
        "newTargets": 0,
        "predictionMet": sum(r["met"] for r in rows.values()) >= 2,
        "pass": all(r["pass"] for r in rows.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    b.decoder.print_report(report(parser.parse_args().folder))

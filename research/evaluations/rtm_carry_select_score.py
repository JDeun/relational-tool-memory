"""R1610. Separate the value of routing from the value of the internal write."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_select as study
import torch

LOCK = "a3dc802e1d371d957f856dd25156564e4e15ccdac1cc0eca6b2a93ecf378a014"
OLD = "ebb78c289acddda712c608a402ca63d7deae21f81eb1827e7745925547d4c2e6"
b, direct, score = study.b, study.earlier.direct, study.earlier.score


def report(folder):
    doc = b.fresh.read(study.PATH)
    assert study.timing.digest(doc) == LOCK and study.prepare(folder) == doc
    path = study.internal.root / "rtm-autoresearch-1608-decay.json"
    assert b.decoder.sha256_file(path) == OLD
    old = json.loads(path.read_bytes())
    _, x, t, y, phase, novel = direct.load()
    _, base = study.timed.inputs()
    weights = score.paired.draws()
    mask = np.asarray(doc["selected"])
    assert mask.shape == y.shape and mask.dtype == np.bool_
    masks = {
        "all": np.ones_like(y, dtype=bool),
        "active": np.isin(phase, [1, 2]),
        "stable": phase == 0,
        "change": phase == 1,
        "fault": phase == 2,
        "returned": phase >= 3,
        "selected": mask,
        "skipped": ~mask,
    }
    counts = {
        k: {"n": int(v.sum()), "called": int(mask[v].sum())} for k, v in masks.items()
    }
    rows = {}
    for m, v in doc["models"].items():
        panels = [old["models"][m]["panels"][k] for k in direct.phases.IDS]
        keys = set(panels[0]["margins"]) - {"best908"}
        assert len(keys) == 247
        extra = {
            k: np.array([p["brier"] + p["margins"][k] for p in panels])
            for k in sorted(keys)
        }
        predictions = {k: np.asarray(z) for k, z in v["outputs"].items()}
        losses = {k: (p - y) ** 2 for k, p in predictions.items()}
        np.testing.assert_allclose(
            [p["brier"] for p in panels],
            losses["always"].mean((1, 2)),
            atol=1e-12,
            rtol=0,
        )
        np.testing.assert_allclose(
            extra["decay_bilinear_observed"],
            losses["direct"].mean((1, 2)),
            atol=1e-12,
            rtol=0,
        )
        for k in ("zero", "linear", "late", "reverse", "always"):
            extra["select_" + k] = losses[k].mean((1, 2))
        assert len(extra) == 252
        row = direct.compare(
            predictions["selected"],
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
        diff = {k: l - losses["selected"] for k, l in losses.items() if k != "selected"}
        diff["removed"] = (base - y) ** 2 - losses["selected"]
        diff["routing"] = losses["direct"] - losses["zero"]
        np.testing.assert_allclose(
            diff["routing"] + diff["zero"], diff["direct"], atol=1e-12, rtol=0
        )
        paired = {
            k: {s: score.paired.estimate(z, weights, msk) for s, msk in masks.items()}
            for k, z in diff.items()
        }
        met = (
            paired["always"]["stable"]["mean"] > 0
            and paired["direct"]["active"]["mean"] > 0
        )
        overall = all(paired[k]["all"]["mean"] > 0 for k in ("direct", "zero"))
        rows[m] = row | {
            "paired": paired,
            "phaseMet": met,
            "overallMet": overall,
            "controls": len(extra),
        }
    focus = [rows[m] for m in ("olmo-1b", "qwen-2b")]
    return {
        "run": 1610,
        "forecasts": LOCK,
        "parent": OLD,
        "heldTargets": y.size,
        "newTargets": 0,
        "calls": counts,
        "models": rows,
        "predictionMet": all(r["phaseMet"] for r in focus)
        and any(r["overallMet"] for r in focus),
        "pass": all(r["pass"] for r in rows.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    b.decoder.print_report(report(parser.parse_args().folder))

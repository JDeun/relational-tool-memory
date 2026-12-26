"""R1586. Paired stability, recovery and accuracy tests with fixed interval masses."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import rtm_carry_attribution as attribution
import rtm_carry_onset_score as earlier
import rtm_carry_preserve as study
import torch

LOCK = "7bc02bbef132441bc0eb63618d66aa1d18d87325b53bb83ac5afbaa369c1fbcb"
b, root, direct = study.b, study.root, earlier.direct


def report(folder):
    doc = b.fresh.read(study.PATH)
    assert study.review.prior.digest(doc) == LOCK and study.prepare(folder) == doc
    path = root / "rtm-autoresearch-1583-onset.json"
    assert b.decoder.sha256_file(path) == attribution.LOCK
    old = json.loads(path.read_bytes())
    orig = b.fresh.read(study.timed.PATH)
    assert study.review.prior.digest(orig) == earlier.LOCK
    _, x, t, y, phase, novel = direct.load()
    _, base = study.timed.inputs()
    weights = earlier.paired.draws()
    forecasts = {
        m: {k: np.asarray(v) for k, v in d["predictions"].items()}
        for m, d in doc["models"].items()
    }
    rows = {}
    for m, entry in old["models"].items():
        panels = [entry["panels"][k] for k in direct.phases.IDS]
        keys = set(panels[0]["margins"]) - {"best908"}
        assert len(keys) == 194
        extra = {
            k: np.array([r["brier"] + r["margins"][k] for r in panels])
            for k in sorted(keys)
        }
        extra["onset_" + m + "_review"] = np.array([r["brier"] for r in panels])
        for a in (m, "linear", "bilinear"):
            for k, v in forecasts[a].items():
                if (a, k) != (m, "review"):
                    extra["fixed_" + a + "_" + k] = ((v - y) ** 2).mean((1, 2))
        assert len(extra) == 209
        p = forecasts[m]["review"]
        prior = np.asarray(orig["models"][m]["predictions"]["review"])
        np.testing.assert_allclose(
            ((prior - y) ** 2).mean((1, 2)),
            extra["onset_" + m + "_review"],
            rtol=0,
            atol=1e-12,
        )
        row = direct.compare(
            p, base, y, t, phase, novel, extra, original=x[..., 1].sum(-1)
        )
        for panel in row["panels"].values():
            panel["best"] = min(panel["margins"], key=panel["margins"].get)
            assert abs(panel["gain"] - panel["margins"]["shape_prior_timing"]) < 1e-12
        references = {
            "removed": base,
            "onset": prior,
            "ongoing": forecasts[m]["ongoing"],
            "ended": forecasts[m]["ended"],
            "bilinear": forecasts["bilinear"]["review"],
            "linear": forecasts["linear"]["review"],
        }
        masks = {
            "all": np.ones_like(y, dtype=bool),
            "stable": phase == 0,
            "changed": phase == 1,
            "fault": phase == 2,
            "returned": phase >= 3,
        }
        stats = {
            name: {
                k: earlier.paired.estimate((q - y) ** 2 - (p - y) ** 2, weights, v)
                for k, v in masks.items()
            }
            for name, q in references.items()
        }
        rows[m] = row | {"controls": len(extra), "paired": stats}
    return {
        "run": 1586,
        "parent": attribution.LOCK,
        "forecasts": LOCK,
        "heldTargets": y.size,
        "newTargets": 0,
        "models": rows,
        "pass": all(r["pass"] for r in rows.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(parser.parse_args().folder)
    b.decoder.print_report(result)

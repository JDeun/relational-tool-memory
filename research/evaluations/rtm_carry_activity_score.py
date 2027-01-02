"""R1595. Evaluate activity and tool accuracy separately."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import rtm_carry_activity as study
import rtm_carry_onset_score as earlier
import rtm_carry_preserve_score as previous
import torch

LOCK = "5fd7295d4f3b18fc71b95328691e5130c7c34ad835797343dda4ded0c1cc872b"
b, root, direct = study.b, study.root, earlier.direct


def report(folder):
    doc = b.fresh.read(study.PATH)
    assert study.review.prior.digest(doc) == LOCK and study.prepare(folder) == doc
    path = root / "rtm-autoresearch-1586-preserve.json"
    assert (
        b.decoder.sha256_file(path)
        == "a2e6ccf1b17dc7b27052acf25a0edb86616bc0723a33e696c3e4f8060227ff13"
    )
    old = json.loads(path.read_bytes())
    orig = b.fresh.read(previous.study.PATH)
    assert study.review.prior.digest(orig) == previous.LOCK
    _, x, t, y, phase, novel = direct.load()
    _, base = study.timed.inputs()
    weights = earlier.paired.draws()
    forecasts = {
        m: {k: np.asarray(v) for k, v in d["predictions"].items()}
        for m, d in doc["models"].items()
    }
    both = b.fresh.read(study.timed.PATH)
    assert study.review.prior.digest(both) == earlier.LOCK
    frozen = b.fresh.read(study.source.study.PATH)
    assert study.review.prior.digest(frozen) == study.source.LOCK
    values = np.asarray(frozen["predictions"])
    zero = np.asarray(frozen["mass"])[..., 1:].sum(-1)
    active = np.isin(phase, [1, 2]).astype(float)
    rows = {}
    for m, entry in old["models"].items():
        panels = [entry["panels"][k] for k in direct.phases.IDS]
        keys = set(panels[0]["margins"]) - {"best908"}
        assert len(keys) == 209
        extra = {
            k: np.array([r["brier"] + r["margins"][k] for r in panels])
            for k in sorted(keys)
        }
        extra["fixed_" + m + "_review"] = np.array([r["brier"] for r in panels])
        for a in (m, "linear", "bilinear"):
            for k, v in forecasts[a].items():
                if (a, k) != (m, "review"):
                    extra["activity_" + a + "_" + k] = ((v - y) ** 2).mean((1, 2))
        assert len(extra) == 224
        p = forecasts[m]["review"]
        prior = np.asarray(orig["models"][m]["predictions"]["review"])
        np.testing.assert_allclose(
            ((prior - y) ** 2).mean((1, 2)),
            extra["fixed_" + m + "_review"],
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
            "preserve": prior,
            "full": forecasts[m]["full"],
            "current": forecasts[m]["current"],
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
        rate = np.asarray(doc["models"][m]["activity"]["review"])
        np.testing.assert_allclose(
            values[..., 1] + rate * (values[..., 4] - values[..., 1]),
            p,
            rtol=0,
            atol=1e-12,
        )
        signal = (zero - active) ** 2 - (rate - active) ** 2
        measured = {
            k: earlier.paired.estimate(signal, weights, v) for k, v in masks.items()
        }
        residual = np.asarray(both["models"][m]["predictions"]["review"]) - p
        by = direct.phases.gain_groups(
            (p - y) ** 2, (prior - y) ** 2, t, direct.phases.phase_masks(phase)
        )
        rows[m] = row | {
            "controls": len(extra),
            "paired": stats,
            "activity": measured,
            "vsPreserve": by,
            "remainingMeanAbs": float(abs(residual).mean()),
        }
    return {
        "run": 1595,
        "parent": "a2e6ccf1b17dc7b27052acf25a0edb86616bc0723a33e696c3e4f8060227ff13",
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

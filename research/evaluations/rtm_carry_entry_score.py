"""R1614. Compare entry direction with identical timing and retained history."""

import json

import numpy as np
import rtm_carry_entry as study
import torch

LOCK = "84c3e1c4c1d5be7ea5c389a60bbce3573f329adddc2a7007c62749b82d34dff2"
b, direct, paired = study.b, study.split.earlier.direct, study.prior.paired


def report():
    assert b.decoder.sha256_file(study.PATH) == LOCK
    src = study.PATH.with_name("rtm-autoresearch-1610-select.json")
    assert b.decoder.sha256_file(src) == study.prior.OLD
    old = json.loads(src.read_bytes())
    with np.load(study.PATH, allow_pickle=False) as f:
        assert str(f["parent"]) == study.prior.LOCK and tuple(f["names"]) == study.NAMES
        p, enter = f["forecasts"], f["entry"]
    _, x, t, y, phase, novel = direct.load()
    _, base = study.timed.inputs()
    assert p.shape == (2, 11, *y.shape) and 0 <= p.min() <= p.max() <= 1
    weights = paired.draws()
    predictions = dict(zip(study.NAMES, p.transpose(1, 0, 2, 3, 4), strict=True))
    losses = {m: (z - y) ** 2 for m, z in predictions.items()}
    masks = {
        "all": np.ones_like(enter),
        "entry": enter,
        "outside": ~enter,
        "stable": phase == 0,
        "active": np.isin(phase, [1, 2]),
        "returned": phase >= 3,
    }
    rows = {}
    for m in study.split.MODELS:
        name = "-" + m
        panels = [old["models"][m]["panels"][k] for k in direct.phases.IDS]
        keys = set(panels[0]["margins"]) - {"best908"}
        assert len(keys) == 252
        extra = {
            k: np.array([r["brier"] + r["margins"][k] for r in panels])
            for k in sorted(keys)
        }
        extra["r1609"] = np.array([r["brier"] for r in panels])
        np.testing.assert_allclose(
            extra["decay_bilinear_observed"],
            losses["bilinear"][0].mean((1, 2)),
            atol=1e-12,
            rtol=0,
        )
        controls = (m, "zero", "linear", "-linear", "bilinear", "-bilinear")
        for k in controls:
            if k != "bilinear":
                extra["entry_" + k] = losses[k][0].mean((1, 2))
        assert len(extra) == 258
        row = direct.compare(
            predictions[name][0],
            base,
            y,
            t,
            phase,
            novel,
            extra,
            original=x[..., 1].sum(-1),
        )
        for r in row["panels"].values():
            r["best"] = min(r["margins"], key=r["margins"].get)
        relative = {k: losses[k][0] - losses[name][0] for k in controls}
        relative["temporary"] = losses[name][1] - losses[name][0]
        stats = {
            k: {s: paired.estimate(d, weights, mask) for s, mask in masks.items()}
            for k, d in relative.items()
        }
        immediate = {
            k: paired.estimate(losses[k][1] - losses[name][1], weights, enter)
            for k in controls
        }
        hit = all(stats[k]["entry"]["mean"] > 0 for k in (m, "zero"))
        both = all(stats[k]["all"]["mean"] > 0 for k in ("bilinear", "-bilinear"))
        rows[m] = row | {
            "controls": len(extra),
            "paired": stats,
            "immediate": immediate,
            "entryMet": hit,
            "overallMet": both,
        }
    focus = [rows[m] for m in ("olmo-1b", "qwen-2b")]
    return {
        "run": 1614,
        "forecasts": LOCK,
        "models": rows,
        "heldTargets": y.size,
        "newTargets": 0,
        "predictionMet": all(r["entryMet"] for r in focus)
        and any(r["overallMet"] for r in focus),
        "pass": all(r["pass"] for r in rows.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())

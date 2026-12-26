"""R2656–2659. Post-hoc projection on the line from constant to direct, without outcomes."""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_crossed as crossed
import rtm_carry_online_current_spread_trial as trial
import torch

seal = trial.seal
names = trial.frozen.CANDIDATES
REF = "5d3e01054e606e1e45c32657989ed46ea739d8d46ce97d73d139eb64fe3301a2"
FROZEN = "107090d6d251ae2bdc37ab37b5a8b0e2f5341d287aab7de1c27cfc769d511d4a"


def project(a, d, h):
    diff = d - a
    mass = trial.W[:, None]
    den = float(np.sum(mass * diff**2))
    num = float(np.sum(mass * diff * (h - a)))
    rate = float(np.clip(num / den, 0, 1)) if den > 0 else 0.0
    p = a + rate * diff
    residual = float(np.sum(mass * (p - h) ** 2))
    for end in (a, d):
        assert float(np.sum(mass * (end - p) * (p - h))) >= -1e-12
        assert residual <= float(np.sum(mass * (end - h) ** 2)) + 1e-12
    return p, {
        "lambda": rate,
        "numerator": num,
        "denominator": den,
        "residual": residual,
    }


def inputs():
    assert seal.sha(trial.frozen.PATH) == FROZEN
    with np.load(trial.frozen.PATH) as f:
        assert tuple(f["names"]) == trial.NAMES
        v = dict(zip(trial.NAMES, np.moveaxis(f["forecast"], 1, 0), strict=True))
    fits = {}
    for name in names:
        v["p/" + name], fits[name] = project(v["constant"], v["direct"], v[name])
    return v, fits


def collapse(delta, mask, samples):
    # First average within paired schedules, then aggregate the two environments equally.
    assert delta.shape == (2, 256, 64) and mask.shape == (256, 64)
    avg = delta.mean(0)
    cells = []
    boot = []
    for i, draw in enumerate(samples):
        s = slice(i * 128, (i + 1) * 128)
        m = mask[s]
        if not m.any():
            raise ValueError("empty environment mask")
        cells.extend([float(v[m].mean()) for v in delta[:, s]])
        den = draw @ m.sum(1)
        if not (den > 0).all():
            raise ValueError("empty resampled mask")
        boot.append((draw @ (avg[s] * m).sum(1)) / den)
    point = float(np.mean(cells))
    np.testing.assert_allclose(
        point,
        np.mean([avg[s][mask[s]].mean() for s in (slice(128), slice(128, None))]),
        atol=1e-14,
        rtol=0,
    )
    return {"mean": point, "cells": cells}, np.mean(boot, 0)


def report(lock):
    v, fits = inputs()
    path = seal.SEAL.with_name("rtm-autoresearch-2654-spread.json")
    assert seal.sha(path) == lock == REF
    ref = json.loads(path.read_text())
    items = seal.panel.b.fresh.read(seal.panel.PATH)["entries"]
    truth = []
    for item in items:
        target = seal.target(item["version"])
        assert seal.sha(target) == ref["sources"][str(item["version"])]["sha256"]
        truth.append(trial.decode(item, seal.panel.b.fresh.read(target), ref["seal"]))
    y, phase = [np.concatenate(t) for t in zip(*truth, strict=True)]
    matched = np.array([item["matched"] for item in items], bool).reshape(256)
    masks = {
        "all": np.ones_like(phase, bool),
        "matchedReturn": matched[:, None] & (phase == 3),
    }
    risk = {
        k: np.average((v[k] - y[:, None, :]) ** 2, axis=2, weights=trial.W)
        for k in ("constant", "direct", *names, *["p/" + n for n in names])
    }
    gains = {}
    for k in names:
        a, d, h, p = [risk[key] for key in ("constant", "direct", k, "p/" + k)]
        gains[k] = {"D-H": d - h, "D-P": d - p, "P-H": p - h, "A-H": a - h}
        np.testing.assert_allclose((d - p) + (p - h), d - h, atol=1e-14, rtol=0)
    gains["average"] = {
        key: np.mean([gains[k][key] for k in names], axis=0) for key in gains[names[0]]
    }
    samples = [trial.draws(seed) for seed in seal.SEEDS]
    rows = {}
    draws = {}
    for name, parts in gains.items():
        for key, delta in parts.items():
            for tag, mask in masks.items():
                label = f"{name}/{key}/{tag}"
                r, boot = collapse(delta, mask, samples)
                if name == "average":
                    np.testing.assert_allclose(
                        boot,
                        np.mean([draws[f"{k}/{key}/{tag}"] for k in names], 0),
                        rtol=0,
                        atol=1e-14,
                    )
                if name != "average" and key == "D-H":
                    checks = [
                        ref["primary"]["contrasts"][f"{e}/{s}/{name}/direct/{tag}"][
                            "mean"
                        ]
                        for e in ("usual", "shifted")
                        for s in trial.frozen.SCHEDULES
                    ]
                    np.testing.assert_allclose(r["cells"], checks, rtol=0, atol=1e-13)
                rows[label] = r
                draws[label] = boot
    assert len(rows) == 40
    crit = crossed.intervals(rows, list(draws.values()))
    gain = rows["average/D-H/all"]["mean"]
    return {
        "run": 2659,
        "reference": lock,
        "frozen": FROZEN,
        "fits": fits,
        "rows": rows,
        "critical": crit,
        "fraction": rows["average/D-P/all"]["mean"] / gain if gain > 0 else None,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))

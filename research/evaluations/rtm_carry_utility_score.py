"""R1599. Test the preregistered temporal loss against paired direct controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_detection as diagnostic
import rtm_carry_utility as study
import torch

LOCK = "100ae45415875db2964a2830acc0f67abba639f826a4bcf97b6df2f8e01ad308"
b, direct, prior = diagnostic.b, diagnostic.direct, diagnostic.prior
paired = prior.earlier.paired


def reference():
    path = prior.root / "rtm-autoresearch-1595-activity.json"
    assert b.decoder.sha256_file(path) == diagnostic.LOCK
    old = json.loads(path.read_bytes())["models"]
    best = []
    for panel in direct.phases.IDS:
        cases = [m["panels"][panel] for m in old.values()]
        best.append(min(r["brier"] + min(r["margins"].values()) for r in cases))
    frozen = b.fresh.read(prior.study.source.study.PATH)
    assert study.timing.digest(frozen) == prior.study.source.LOCK
    values = np.array(frozen["predictions"])
    zero = np.array(frozen["mass"])[..., 1:].sum(-1)
    return np.array(best), values, zero


def gains(a, b, y, active, u, v):
    parts = diagnostic.decompose(u, v, a, b, active, y)
    return {k: parts[k] for k in ("detection", "weighted", "residual", "tool")}


def report(folder):
    doc = b.fresh.read(study.PATH)
    assert study.timing.digest(doc) == LOCK and study.prepare(folder) == doc
    best, values, zero = reference()
    _, _, _, y, phase, _ = direct.load()
    active = np.isin(phase, [1, 2]).astype(float)
    u, v = values[..., 1], values[..., 4]
    masks = {
        "all": np.ones_like(y, dtype=bool),
        "stable": phase == 0,
        "change": phase == 1,
        "fault": phase == 2,
        "returned": phase >= 3,
    }
    weights = paired.draws()
    models = doc["models"]
    assert set(models) == {
        f"{s}_{t}" for s in ("linear", "bilinear") for t in study.train.MODES
    }
    rows = {}
    for m, d in models.items():
        q = np.asarray(d["activity"])
        pred = np.asarray(d["tool"])
        np.testing.assert_allclose(u + (v - u) * q, pred, atol=1e-12, rtol=0)
        ref = np.asarray(models[m.split("_")[0] + "_detection"]["activity"])
        loss = ((pred - y) ** 2).mean((1, 2))
        delta = gains(zero, q, y, active, u, v)
        relative = gains(ref, q, y, active, u, v)
        panels = {}
        for j, k in enumerate(direct.phases.IDS):
            diff = {name: float(z[j].mean()) for name, z in relative.items()}
            panels[k] = {
                "brier": float(loss[j]),
                "vsBest": float(best[j] - loss[j]),
                "vsDetection": diff,
            }
        paired_off = {
            k: paired.estimate(delta["tool"], weights, mask)
            for k, mask in masks.items()
        }
        stats = {
            k: {name: float(z[mask].mean()) for name, z in delta.items()}
            for k, mask in masks.items()
        }
        paired_ref = {
            k: paired.estimate(relative[k], weights, masks["all"])
            for k in ("weighted", "tool")
        }
        count = sum(
            r["vsDetection"]["weighted"] > 0 and r["vsDetection"]["tool"] > 0
            for r in panels.values()
        )
        rows[m] = {
            "panels": panels,
            "jointWins": count,
            "pairedOff": paired_off,
            "meanVsOff": stats,
            "pairedVsDetection": paired_ref,
            "marginMet": bool((best - loss >= 0.0005).all()),
        }
    return {
        "run": 1599,
        "parent": LOCK,
        "reference": diagnostic.LOCK,
        "primary": study.PRIMARY,
        "heldTargets": y.size,
        "newTargets": 0,
        "models": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    b.decoder.print_report(report(parser.parse_args().folder))

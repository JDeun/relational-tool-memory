"""R904. Certify the empirical ceiling for monotone rescaling of positive discounts."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_monotone_limit as isotonic
import rtm_pair_gap_score as score
import torch


def bound(g, off, verified, t, y, strongest):
    d = off - verified
    active = t[:, None] & (g > 0)
    value = np.zeros_like(verified)
    slack = 0.0
    if active.any():
        value[active], gap = isotonic.solve(
            g[active], d[active], (y - verified)[active]
        )
        slack = gap * active.mean()
    original = np.mean((y - verified - d * g) ** 2)
    loss = np.mean((y - verified - d * value) ** 2)
    zero = np.mean((y - verified) ** 2)
    free = np.where(
        active,
        np.clip(y, np.minimum(off, verified), np.maximum(off, verified)),
        verified,
    )
    lower = np.mean((y - free) ** 2)
    assert lower - 1e-12 <= loss <= min(original, zero) + 1e-12
    assert np.all(value[~active] == 0)
    upper = float(strongest - loss + slack)
    return {
        "original": float(original),
        "zero": float(zero),
        "calibrated": float(loss),
        "perRequest": float(lower),
        "levels": len(np.unique(value)),
        "active": int(active.sum()),
        "certificate": float(slack),
        "gainUpper": upper,
        "below": upper < 0.001,
    }


def report(folder, ref):
    x, t, y, _, gates, audit = score.load(folder)
    saved = json.loads(ref.read_bytes())
    assert saved["inputs"] == audit["inputs"] and audit["models"] == saved["models"]
    _, off, on, _ = score.trial.choice.decode(x)
    checked = np.where(t[..., None], on, off)
    keys = ("linear", "bilinear", *audit["models"])
    panels = {}
    for i, panel in enumerate(score.PANELS):
        loss = saved["panels"][panel]["brier"]
        strongest = min(loss[k] for k in ("linear", "bilinear", "verified", "drop"))
        rows = {}
        for k in keys:
            rows[k] = bound(gates[k][i], off[i], checked[i], t[i], y[i], strongest)
            np.testing.assert_allclose(rows[k]["original"], loss[k], atol=1e-12, rtol=0)
        panels[panel] = rows
    return {
        "run": 904,
        "heldTargets": 3072,
        "newTargets": 0,
        "usesHeldLabels": True,
        "panels": panels,
        "closeRescaling": {
            k: any(row[k]["below"] for row in panels.values()) for k in keys
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    isotonic.check()
    score.b.decoder.print_report(report(args.folder, args.reference))

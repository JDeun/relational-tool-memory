"""R2671–2674. Post-hoc phase contrasts from frozen predictions and signed targets."""

import json
import sys

import numpy as np
import rtm_carry_online_current_spread_project as prev
import torch

trial = prev.trial
seal = trial.seal
CONTROLS = ("constant", "full", "direct", "relationOff")


def simultaneous(rows, draws):
    if any(v is None or np.ptp(v) == 0 or v.std(ddof=1) == 0 for v in draws):
        for row in rows.values():
            row["bounds"] = None
        return None
    return prev.crossed.intervals(rows, draws)


def report(lock):
    v, _ = prev.inputs()
    path = seal.SEAL.with_name("rtm-autoresearch-2654-spread.json")
    assert seal.sha(path) == lock == prev.REF
    ref = json.loads(path.read_text())
    items = seal.panel.b.fresh.read(seal.panel.PATH)["entries"]
    truth = []
    for item in items:
        path = seal.target(item["version"])
        assert seal.sha(path) == ref["sources"][str(item["version"])]["sha256"]
        truth.append(trial.decode(item, seal.panel.b.fresh.read(path), ref["seal"]))
    y, phase = [np.concatenate(t) for t in zip(*truth, strict=True)]
    matched = np.array([item["matched"] for item in items], bool).reshape(256)
    masks = {
        "change": phase == 1,
        "fault": phase == 2,
        "matchedReturn": matched[:, None] & (phase == 3),
    }
    risk = {
        k: np.average((v[k] - y[:, None, :]) ** 2, axis=2, weights=trial.W)
        for k in (*prev.names, *CONTROLS, "none")
    }
    samples = [trial.draws(seed) for seed in seal.SEEDS]
    rows = {}
    draws = []
    for name in prev.names:
        for control in CONTROLS:
            delta = risk[control] - risk[name]
            for phase, mask in masks.items():
                tag = f"{name}/{control}/{phase}"
                cells = []
                for i, e in enumerate(("usual", "shifted")):
                    sl = slice(i * 128, (i + 1) * 128)
                    for t, s in enumerate(trial.frozen.SCHEDULES):
                        row = ref["rows"][e][s]["candidates"][name]
                        verified = row["protect"][phase]["mean"]
                        if mask[sl].any():
                            base = (risk["none"][t, sl] - risk[control][t, sl])[
                                mask[sl]
                            ].mean()
                            cells.append(float(verified - base))
                        else:
                            cells.append(None)
                try:
                    r, boot = prev.collapse(delta, mask, samples)
                except ValueError as err:
                    if str(err) not in (
                        "empty environment mask",
                        "empty resampled mask",
                    ):
                        raise
                    r = {
                        "cells": cells,
                        "mean": None if None in cells else float(np.mean(cells)),
                    }
                    boot = None
                if None not in cells:
                    np.testing.assert_allclose(r["cells"], cells, rtol=0, atol=1e-13)
                rows[tag] = r
                draws.append(boot)
    assert len(rows) == 48
    critical = simultaneous(rows, draws)
    counts = {k: m.reshape(2, 128, 64).sum((1, 2)).tolist() for k, m in masks.items()}
    return {
        "run": 2674,
        "reference": lock,
        "frozen": prev.FROZEN,
        "counts": counts,
        "rows": rows,
        "critical": critical,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))

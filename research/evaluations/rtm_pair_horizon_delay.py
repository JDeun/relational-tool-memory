"""R895. Exhaust the nonnegative deferral thresholds without tuning the primary evaluation."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_pair_horizon_score as primary
import torch

task, wait, trial, b = primary.task, primary.wait, primary.trial, primary.b


def path(scores, thresholds):
    assert scores.shape == (8, 8)
    n = task.N[:-1]
    cut = scores[:, :-1] * n / (n - 1)
    times = np.full((len(thresholds), 8), 8, dtype=int)
    for j in range(8):
        for g in np.argsort(-scores[:, j], kind="stable"):
            ready = (times[:, g] == 8) & ((times < 8).sum(-1) < 2)
            if j < 7:
                ready &= cut[g, j] > thresholds
            times[ready, g] = j
    assert np.all((times < 8).sum(-1) == 2)
    return times


def sweep(scores, no_check, full, threshold):
    n = task.N[:-1]
    cuts = scores[:, :-1] * n / (n - 1)
    edges = np.unique(np.r_[0.0, cuts[cuts > 0]])
    mid = edges[:-1] + 0.5 * np.diff(edges)
    mid = np.where(mid < edges[1:], mid, edges[:-1])
    trial_points = np.r_[edges, mid, edges[-1] + 1, threshold]
    plan = primary.schedule(scores, threshold)
    curves = []
    for j in range(0, 128, 8):
        times = path(scores[j : j + 8], trial_points)
        e = len(edges)
        np.testing.assert_array_equal(times[: e - 1], times[e : 2 * e - 1])
        np.testing.assert_array_equal(times[e - 1], times[-2])
        np.testing.assert_array_equal(times[-1], plan[j : j + 8])
        active = times[:e, :, None] <= np.arange(8)
        loss = np.where(active, full[j : j + 8], no_check[j : j + 8])
        curves.append(loss.mean((1, 2)))
    values = np.asarray(curves)
    average = values.mean(0)
    fixed = np.where(plan[:, None] <= np.arange(8), full, no_check).mean()
    np.testing.assert_allclose(
        average[np.searchsorted(edges, threshold, side="right") - 1],
        fixed,
        atol=1e-12,
        rtol=0,
    )
    i = average.argmin()
    free = values.min(1).mean()
    assert free <= average[i] + 1e-12 and average[i] <= fixed + 1e-12
    return {
        "thresholdCount": len(edges),
        "bestThreshold": float(edges[i]),
        "best": float(average[i]),
        "perBlock": float(free),
        "fixed": float(fixed),
        "gain": float(fixed - average[i]),
    }


def assess(x, t, y, threshold, residual, ref):
    r, off, on, p = trial.choice.decode(x)
    base = r * (1 - r) * (on - off) ** 2
    no_check = (p - y) ** 2
    full = (np.where(t[:, None], on, off) - y) ** 2
    keys = (
        "linear",
        "bilinear",
        "removed",
        "wait",
        "uniform",
        "value",
        "uncertainty",
        "recent",
    )
    strongest = min(ref["brier"][k] for k in keys)
    items = {
        k: sweep(base + delta, no_check, full, threshold)
        for k, delta in residual.items()
    }
    direct = min(items[k]["best"] for k in ("linear", "bilinear", "removed"))
    for k, row in items.items():
        np.testing.assert_allclose(row["fixed"], ref["brier"][k], atol=1e-12, rtol=0)
        row["gainVsBestFixed"] = strongest - row["best"]
        row["gainVsBestTunedDirect"] = direct - row["best"]
        row["belowThreshold"] = row["gainVsBestFixed"] < 0.0005
    return items


def run(path, reference):
    saved = json.loads(reference.read_bytes())
    source = b.fresh.read(trial.ROOT / "rtm-autoresearch-894-inputs.json.gz")
    assert (
        trial.digest(source) == saved["digest"]
        and source["threshold"] == saved["threshold"]
    )
    residual, _ = primary.controls(source)
    residual["removed"] = np.zeros_like(residual["linear"])
    if path:
        for m in primary.MODELS:
            p, check = primary.model(path / f"r894-{m}.json.gz", m, saved["digest"])
            assert saved["models"][m] == check
            residual[m] = p["residual"]
    x, t, y = wait.error.data()
    panels = {}
    for i, k in enumerate(wait.error.names):
        panels[k] = assess(
            x[i],
            t[i],
            y[i],
            source["threshold"],
            {name: v[i] for name, v in residual.items()},
            saved["panels"][k],
        )
    return {
        "run": 895,
        "newTargets": 0,
        "heldTargets": 3072,
        "usesHeldLabels": True,
        "panels": panels,
        "closeCommonThreshold": {
            m: any(p[m]["belowThreshold"] for p in panels.values()) for m in residual
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    b.decoder.print_report(run(args.folder, args.reference))

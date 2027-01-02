"""Aggregate time only outside traces. Audit each trace and each called layer."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_seam_run as run
import torch

DATA = ("h", "amp", "g", "score", "tail", "final", "keep", "calls")


def exact(x, y):
    return x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()


def validate(z, name, widths, plan, rng):
    n = len(widths)
    nr = len(run.PATHS)
    size = (n, nr)
    spec = {
        "h": (8, 8),
        "amp": (8,),
        "g": (8, 8),
        "score": (8,),
        "tail": (8,),
        "final": (8,),
        "keep": (8,),
        "calls": (52,),
    }
    for k in DATA:
        dtype = {"h": name, "g": name, "keep": "bool", "calls": "int64"}.get(
            k, "float64"
        )
        for prefix, dims in (("live_", size), ("", (run.REPEATS, *size))):
            x = z[prefix + k]
            if (
                x.shape != (*dims, *spec[k])
                or x.dtype != np.dtype(dtype)
                or not np.isfinite(x).all()
            ):
                raise ValueError("Missing measurements: " + k)
    for k, dims in (
        ("ns", (run.REPEATS, *size)),
        ("order", (run.REPEATS, *size)),
        ("live_entry", (*size, 52)),
        ("live_spans", (*size, 53)),
        ("live_peak", size),
    ):
        x = z[k]
        if x.shape != dims or x.dtype != np.int64 or (x < 0).any():
            raise ValueError("Unexpected " + k)
    if (z["ns"] <= 0).any() or (z["live_peak"] <= 0).any():
        raise ValueError("Empty timing or peak")
    for rep in range(run.REPEATS):
        for i in range(n):
            if not np.array_equal(z["order"][rep, i], rng.permutation(nr)):
                raise ValueError("Unexpected timing schedule")
    if not np.array_equal(z["live_peak"], z["live_spans"].max(-1)):
        raise ArithmeticError("Incomplete peak accounting")
    masks = abs(z["live_score"]) < run.prev.THRESHOLD
    calls = np.where(np.arange(52) <= plan[1], 8, masks.sum(-1)[..., None])
    if (
        not exact(calls, z["live_calls"])
        or not exact(masks, z["live_keep"])
        or np.any(z["live_entry"][calls == 0])
        or np.any(z["live_entry"][calls > 0] <= 0)
    ):
        raise ArithmeticError("Inconsistent row selection")
    return calls


def summarize(z, name, widths, plan, rng):
    calls = validate(z, name, widths, plan, rng)
    byte_count = np.dtype(name).itemsize
    summaries = {}
    for j, arm in enumerate(run.ARMS):
        changed = []
        pair = [j, j + len(run.ARMS)]
        for k in DATA:
            for idx in pair:
                for rep in range(run.REPEATS):
                    if not exact(z[k][rep, :, idx], z["live_" + k][:, idx]):
                        changed.append([k, idx, rep])
            if not exact(z["live_" + k][:, j], z["live_" + k][:, pair[1]]):
                changed.append([k, "methods"])
        expected = calls[:, j] * widths[:, None] * 8 * byte_count
        expected[:, :15] = 0
        expected[:, 38:] = 0
        measured = z["live_entry"][:, j] - z["live_entry"][:, pair[1]]
        bad = np.argwhere(expected != measured)
        spans = z["live_spans"][:, pair]
        peak = z["live_peak"][:, pair]
        ns = z["ns"][:, :, pair].sum(axis=1)
        recurrent = spans[:, :, 16:39].max(axis=2)
        savings = peak[:, 0] - peak[:, 1]
        scores = z["live_final"][:, j] > 0
        base = z["live_final"][:, 0] > 0
        item = {
            "pending": int(z["live_keep"][:, j].sum()),
            "signDifferencesFromBase": int((scores != base).sum()),
            "bitDifferences": changed,
            "entryDisagreements": bad.tolist(),
            "suffixSavings": np.unique(measured[:, 38:][calls[:, j, 38:] > 0]).tolist(),
            "entryMinimum": int(measured[expected > 0].min()),
            "entryMaximum": int(measured.max()),
            "peaks": peak.tolist(),
            "spanOfPeak": spans.argmax(axis=-1).tolist(),
            "recurrentPeaks": recurrent.tolist(),
            "maxRecurrentSaving": int(recurrent[:, 0].max() - recurrent[:, 1].max()),
            "peakSaving": int(peak[:, 0].max() - peak[:, 1].max()),
            "smaller": int((savings > 0).sum()),
            "equal": int((savings == 0).sum()),
            "larger": int((savings < 0).sum()),
            "ns": ns.tolist(),
            "totalNs": ns.sum(axis=0).tolist(),
            "timeWins": int((ns[:, 0] > ns[:, 1]).sum()),
            "equalBits": not changed,
            "entryMatches": len(bad) == 0,
            "lowerPeaks": bool((savings > 0).all()),
            "faster": bool((ns[:, 1] < ns[:, 0]).all()),
        }
        item["passed"] = all(
            item[x] for x in ("equalBits", "entryMatches", "lowerPeaks", "faster")
        )
        summaries[arm] = item
    return summaries


def audit(folder, seal):
    path = folder / "seam.json"
    raw = io.load(path, seal)
    if json.loads(path.read_text()) != {
        **run.meta(),
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Unexpected inputs")
    torch.set_num_threads(1)
    report = {"registration": run.REG, "seal": seal, "results": {}}
    rng = np.random.default_rng(run.ORDER)
    items = []
    for name in run.KINDS:
        _, _, examples = run.prev.base.examples(getattr(torch, name), run.SEEDS)
        widths = np.array([int(loc[:, 0].max()) + 1 for _, loc in examples])
        truth = np.stack([run.prev.base.answer(*x) for x in examples])
        for p in run.PLANS:
            key = f"{name}_{p}"
            z = run.prev.base.group(raw, key)
            stats = summarize(z, name, widths, run.prev.PLANS[p], rng)
            for j, arm in enumerate(run.ARMS):
                stats[arm]["hits"] = [
                    int(((z["live_final"][:, i] > 0) == truth).sum())
                    for i in (j, j + len(run.ARMS))
                ]
            items.extend(stats.values())
            report["results"][key] = stats
    report["all"] = {
        k: all(x[k] for x in items)
        for k in ("equalBits", "entryMatches", "lowerPeaks", "faster", "passed")
    }
    return report


if __name__ == "__main__":
    print(
        json.dumps(
            audit(Path(sys.argv[1]), sys.argv[2]), sort_keys=True, allow_nan=False
        )
    )

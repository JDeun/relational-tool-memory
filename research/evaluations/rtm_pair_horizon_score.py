"""R894. Same information and inspection count for every learned stopping policy."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_pair_horizon as task
import torch

trial, b, train, wait = task.trial, task.b, task.train, task.wait
N = task.N
ROOT = trial.ROOT
MODELS = wait.models


def linear(memory, delta, w):
    return 2 * (delta @ w)[:, 1::2].sum(-1)


def bilinear(memory, delta, w):
    return ((2 * delta @ w) * (2 * memory[:, 16:24])).sum(-1)


def controls(source):
    data = source["sets"]
    m, d = train.tensors(data[:4], "cpu")
    y = train.labels(data[:4], "cpu")
    held, change = train.tensors(data[4:], "cpu")
    out, reports = {}, {}
    for key, fn in (("linear", linear), ("bilinear", bilinear)):
        w, history = train.train(fn, m, d, y)
        out[key] = fn(held, change, w).numpy().reshape(3, 128, 8)
        assert not fn(held, change, torch.zeros_like(w)).any()
        assert not fn(held, torch.zeros_like(change), w).any()
        reports[key] = {"matrix": w.tolist(), "loss": history}
    return out, reports


def schedule(score, threshold):
    assert score.shape == (128, 8) and np.isfinite(score).all() and threshold >= 0
    times = np.full(128, 8)
    for i in range(0, 128, 8):
        left = 2
        for j in range(8):
            ids = []
            for g in range(i, i + 8):
                if times[g] == 8 and (
                    j == 7 or score[g, j] * N[j] > threshold * (N[j] - 1)
                ):
                    ids.append(g)
            best = sorted(ids, key=lambda g: (-score[g, j], g))[:left]
            times[best] = j
            left -= len(best)
    assert ((times < 8).reshape(16, 8).sum(-1) == 2).all()
    return times


def plan(scores, threshold):
    times = schedule(scores, threshold)
    for j in range(1, 8):
        altered = scores.copy()
        altered[:, j:] = 1 - altered[::-1, j:]
        candidate = schedule(altered, threshold)
        np.testing.assert_array_equal(times.clip(max=j), candidate.clip(max=j))
    return times


def model(path, name, key):
    proof = b.fresh.read(path)
    assert proof["inputs"] == key and proof["model"] == name and proof["run"] == 894
    assert len(proof["trainingLoss"]) == 64 and np.isfinite(proof["trainingLoss"]).all()
    assert (
        np.asarray(proof["matrix"]).shape == (8, 8)
        and np.isfinite(proof["matrix"]).all()
    )
    p = {k: np.array(v).reshape(3, 128, 8) for k, v in proof["predictions"].items()}
    assert all(np.isfinite(v).all() and np.abs(v).max() <= 1 for v in p.values())
    ordinary = list(proof["ordinary"].values())
    retained = sum(v["cases"] for v in ordinary) == 612 and all(
        v["maxLogitDelta"] == 0 for v in ordinary
    )
    max_diff = max(
        proof["withdraw"],
        proof["restore"],
        proof["remove"],
        float(np.abs(p["restored"] - p["residual"]).max()),
        float(np.abs(p["retracted"]).max()),
        float(np.abs(p["removed"]).max()),
    )
    return p, {
        "sha256": b.decoder.sha256_file(path),
        "ordinary": retained,
        "maxDiff": max_diff,
        "trainSeconds": proof["trainSeconds"],
        "readSeconds": proof["readSeconds"],
        "peakBytes": proof["peakBytes"],
        "pass": retained and max_diff <= 1e-6,
    }


def immediate(x, no_check, full, ref):
    score = trial.choice.scores(x[:, 0], {})
    losses = {"none": no_check}
    for k, v in score.items():
        w = trial.choice.selection.allocate(v.reshape(4, 32)).reshape(128, 1)
        losses[k] = no_check + w * (full - no_check)
    times = np.array(ref["schedules"]["wait"]["times"])
    losses["wait"] = np.where(times[:, None] <= np.arange(8), full, no_check)
    for k, values in losses.items():
        np.testing.assert_allclose(values.mean(), ref["brier"][k], atol=1e-12, rtol=0)
    return losses


def panel(x, t, y, novel, results, threshold, ref, proofs):
    v = task.value(x)
    times = {k: plan(v + delta, threshold) for k, delta in results.items()}
    times["removed"] = plan(v, threshold)
    for m in proofs:
        np.testing.assert_array_equal(times[m + "Removed"], times["removed"])
        np.testing.assert_array_equal(times[m + "Restored"], times[m])
    _, off, on, p = trial.choice.decode(x)
    no_check = (p - y) ** 2
    full = (np.where(t[:, None], on, off) - y) ** 2
    losses = immediate(x, no_check, full, ref)
    for k, q in times.items():
        losses[k] = np.where(q[:, None] <= np.arange(8), full, no_check)
    brier = {k: float(v.mean()) for k, v in losses.items()}
    target = task.targets(x, t, y)
    mse = {k: float(np.mean((v - target) ** 2)) for k, v in results.items()}
    mse["removed"] = float(np.mean(target**2))
    metrics = {}
    for m in proofs:
        gain = {
            k: brier[k] - brier[m]
            for k in (
                "linear",
                "bilinear",
                "removed",
                "wait",
                "uniform",
                "value",
                "uncertainty",
                "recent",
            )
        }
        no = brier["none"] - brier[m]
        cmp = wait.primary.compare(losses["removed"] - losses[m], novel)
        metrics[m] = {
            "gains": gain,
            "vsNone": no,
            "vsRemoved": cmp,
            "pass": proofs[m]["pass"]
            and min(gain.values()) >= 0.0005
            and no >= 0.001
            and cmp["bounds"][0] > 0
            and cmp["novel"] >= 0,
        }
    return {
        "brier": brier,
        "residualMSE": mse,
        "metrics": metrics,
        "schedule": {
            k: {
                "times": q.tolist(),
                "changes": int((q != times["removed"]).sum()),
                "inspections": np.bincount(q, minlength=9)[:8].tolist(),
            }
            for k, q in times.items()
        },
    }


def report(paths):
    source = task.prepare()
    assert source == b.fresh.read(ROOT / "rtm-autoresearch-894-inputs.json.gz")
    key = trial.digest(source)
    residuals, direct = controls(source)
    proofs = {}
    if paths:
        for m in MODELS:
            p, proofs[m] = model(paths / f"r894-{m}.json.gz", m, key)
            residuals[m] = p["residual"]
            residuals[m + "Removed"] = p["removed"]
            residuals[m + "Restored"] = p["restored"]
    x, t, y, novel, _ = wait.history()
    np.testing.assert_array_equal(
        x, np.asarray([r["x"] for r in source["sets"][4:]]).reshape(x.shape)
    )
    saved = json.loads((ROOT / "rtm-autoresearch-892-wait.json").read_bytes())
    panels = {}
    for i, name in enumerate(wait.error.names):
        panels[name] = panel(
            x[i],
            t[i],
            y[i],
            novel[i],
            {k: v[i] for k, v in residuals.items()},
            source["threshold"],
            saved["panels"][name],
            proofs,
        )
    return {
        "run": 894,
        "newTargets": 0,
        "heldTargets": 3072,
        "simulatedNotices": True,
        "digest": key,
        "threshold": source["threshold"],
        "direct": direct,
        "models": proofs,
        "panels": panels,
        "pass": bool(proofs)
        and all(v["metrics"][m]["pass"] for v in panels.values() for m in MODELS),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path)
    torch.set_num_threads(1)
    b.decoder.print_report(report(parser.parse_args().folder))

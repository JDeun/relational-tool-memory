"""R810. Hold out an entire parser family when learning a long-horizon check selector."""

import argparse
from pathlib import Path

import numpy as np
import rtm_notice_horizon as task
import rtm_notice_trial as lm
import torch

ROOT, b, check = task.ROOT, task.b, task.check
VERSIONS = (803, 806)


def checked_loss(a, c, swap, label):
    # A misbound record selects the history-free path.
    return (np.where(swap[..., None], c, a) - label) ** 2


def trials():
    panels = []
    for version in VERSIONS:
        run, x, y, novel, seal = task.direction.data(version)
        a, c, p, swap, label, mask = [v[task.INDEX] for v in check.panel(run, x, y, novel)]
        memory = task.examples(run, x)
        joint = memory.reshape(*memory.shape[:-1], 2, 2, 2, 2).sum(axis=(-4, -3))
        np.testing.assert_allclose(joint[..., 1, :].sum(-1), p[..., 0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(joint[..., 1, 1], p[..., 0] * a[..., 0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(joint[..., 0, 1], (1 - p[..., 0]) * c[..., 0], rtol=0, atol=1e-12)
        original = (c + p * (a - c) - label) ** 2
        updated = checked_loss(a, c, swap, label)
        fixed = check.evaluate(a, c, p, swap, label, mask)
        allocation = check.allocation(a, c, p)
        for k, w in allocation.items():
            loss = original + w[..., None] * (updated - original)
            assert abs(loss.mean() - fixed["eight"]["brier"][k]) < 1e-12
            assert abs(loss[..., 0].mean() - fixed["first"]["brier"][k]) < 1e-12
        panels.append(
            {
                "source": seal,
                "raw": memory,
                "before": original,
                "benefit": original - updated,
                "novel": mask,
                "allocation": allocation,
            }
        )
    return panels


def scores(train, delta, test):
    x = train.reshape(-1, train.shape[-1])
    mean = x.mean(0)
    scale = x.std(0)
    scale[scale < 1e-10] = 1
    z = (x - mean) / scale
    target = delta.mean(-1).ravel()
    w = np.linalg.solve(z.T @ z + np.eye(x.shape[-1]), z.T @ (target - target.mean()))
    assert np.isfinite(w).all()
    return target.mean() + ((test - mean) / scale) @ w


def evaluate(panels, hidden, i):
    held = panels[i]
    train = panels[1 - i]
    actions = dict(held["allocation"])
    raw = [v["raw"] for v in panels]
    widths = {}
    for key, features in (("linear", raw), ("quadratic", [lm.quadratic(v) for v in raw]), ("internal", hidden)):
        widths[key] = features[i].shape[-1] + 1
        pred = scores(features[1 - i], train["benefit"], features[i])
        actions[key] = check.choose(pred)
        if key == "internal":
            off = scores(features[1 - i], train["benefit"], np.zeros_like(features[i]))
            actions["off"] = check.choose(off)
            np.testing.assert_array_equal(actions["off"], actions["uniform"])
    mask = held["novel"]
    stats = {}
    for k, v in actions.items():
        if k not in ("none", "all"):
            np.testing.assert_allclose(v.sum(-1), 1, rtol=0, atol=1e-12)
        loss = held["before"] - v[..., None] * held["benefit"]
        stats[k] = {
            "eight": float(loss.mean()),
            "first": float(loss[..., 0].mean()),
            "novel": float(loss[mask].mean()),
        }
    gain = {k: s["eight"] - stats["internal"]["eight"] for k, s in stats.items() if k != "internal"}
    novel = stats["none"]["novel"] - stats["internal"]["novel"]
    passed = (
        gain["none"] >= 0.001 and novel >= 0 and min(v for k, v in gain.items() if k not in ("none", "all")) >= 0.0005
    )
    return {
        "source": held["source"],
        "brier": stats,
        "gain": gain,
        "novelVsNone": novel,
        "widths": widths,
        "pass": passed,
    }


def model(panels, file, rows):
    proof = b.fresh.read(file)
    name = proof["model"]
    assert name in lm.infer.MODELS
    ref = b.fresh.read(ROOT / f"rtm-autoresearch-751-{name}.json.gz")
    assert proof["input"] == lm.digest(rows) and proof["bridge"] == b.fresh.BRIDGES[674][name][1]
    assert all(proof[k] == ref[k] for k in ("bridge", "report", "public", "geometry", "calibration"))
    ordinary = proof["ordinary"].values()
    clean = sum(v["cases"] for v in ordinary) == 612 and all(v["maxLogitDelta"] == 0 for v in ordinary)
    anchor = np.asarray(proof["anchors"])[0, 16:]
    hidden = (np.asarray(proof["aligned"]) - anchor).reshape(2, 64, 8, 4, 16)
    assert np.isfinite(hidden).all()
    results = {str(v): evaluate(panels, hidden, i) for i, v in enumerate(VERSIONS)}
    return {
        "model": name,
        "proof": lm.infer.hidden.sha256_file(file),
        "ordinaryPreserved": clean,
        "cohorts": results,
        "advance": clean and all(v["pass"] for v in results.values()),
    }


def audit(panels, files):
    rows = task.rows([p["raw"] for p in panels])
    assert rows == b.fresh.read(ROOT / "rtm-autoresearch-810-inputs.json.gz")["rows"]
    results = [model(panels, file, rows) for file in files]
    assert sorted(v["model"] for v in results) == sorted(lm.infer.MODELS)
    return {
        "run": 810,
        "sourceCheck": "simulated",
        "newTargets": 0,
        "earlyTargets": 512,
        "candidates": len(rows),
        "input": lm.digest(rows),
        "results": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", type=Path, nargs=2)
    args = p.parse_args()
    torch.set_num_threads(1)
    b.decoder.print_report(audit(trials(), args.files))

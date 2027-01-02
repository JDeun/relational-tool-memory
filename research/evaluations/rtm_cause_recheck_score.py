"""R913. Paired realized error reduction for high and low expected-value confirmations."""

import argparse
from pathlib import Path

import numpy as np
import rtm_cause_recheck as replay
import torch

phases = replay.geometry.phases


def select(value, delta, highest=True):
    order = np.argsort(-value if highest else value, axis=-1, kind="stable")
    return np.take_along_axis(delta, order[..., :2], axis=-1).mean(-1)


def compare(diff):
    blocks = diff.reshape(4, 4, -1).mean(-1)
    indices = (
        np.arange(4)[None, :, None],
        np.random.default_rng(90801).integers(4, size=(50000, 4, 4)),
    )
    limits = np.quantile(blocks[indices].mean((1, 2)), [0.025, 0.975])
    return {
        "gain": float(diff.mean()),
        "bounds": limits.tolist(),
        "pass": bool(limits[0] > 0 and diff.mean() > 0),
    }


def decode(rows):
    step, initial, reply, p, gain, q0, q1, f0, f1 = np.moveaxis(rows, -1, 0)
    assert (np.diff(step, axis=-1) > 0).all() and step.min() >= 0 and step.max() < 64
    assert np.isin(reply, (0, 1)).all() and np.isin(initial, (0, 1)).all()
    np.testing.assert_allclose(q0 + q1, 1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(q0 * f0 + q1 * f1, p, rtol=0, atol=1e-12)
    np.testing.assert_allclose(q0 * q1 * (f1 - f0) ** 2, gain, rtol=0, atol=1e-12)
    return step.astype(int), initial != reply, p, gain, np.where(reply == 1, f1, f0)


def report(path):
    archive = replay.b.fresh.read(path)
    mass, t, y, phase, novel, ref = replay.geometry.inputs()
    assert archive["run"] == 913 and archive["inputs"] == ref["inputs"]
    assert [r["version"] for r in archive["sets"]] == list(replay.audit.VERSIONS)
    step, disagree, p, gain, actual = decode(
        np.asarray([r["rows"] for r in archive["sets"]]).reshape(3, 128, 8, 9)
    )
    base = np.where(
        t[..., None], mass[..., 1, :, 1].sum(-1), mass[..., 0, :, 1].sum(-1)
    )
    error = float(np.abs(np.take_along_axis(base, step, -1) - actual).max())
    assert error <= 1e-10
    labels = np.take_along_axis(y, step, -1)
    states = np.take_along_axis(phase, step, -1)
    delta = (p - labels) ** 2 - (actual - labels) ** 2
    high, low = select(gain, delta), select(gain, delta, False)
    uncertain = select(p * (1 - p), delta)
    panels = {}
    for i, k in enumerate(phases.IDS):
        panels[k] = {
            "high": float(high[i].mean()),
            "low": float(low[i].mean()),
            "uncertain": float(uncertain[i].mean()),
            "vsLow": compare(high[i] - low[i]),
            "vsUncertain": compare(high[i] - uncertain[i]),
        }
    masks = {k: states == i for i, k in enumerate(phases.NAMES)}
    masks.update(
        all=np.ones_like(p, bool),
        matched=np.broadcast_to(t[..., None], p.shape),
        unmatched=np.broadcast_to(~t[..., None], p.shape),
        agree=~disagree,
        disagree=disagree,
        novel=np.broadcast_to(novel[..., None], p.shape),
    )
    stats = {
        k: {
            "n": int(mask.sum()),
            "gain": float(delta[mask].mean()),
            "expected": float(gain[mask].mean()),
            "disagree": int(disagree[mask].sum()),
            "worse": int((delta[mask] < 0).sum()),
        }
        for k, mask in masks.items()
    }
    return {
        "run": 913,
        "checks": p.size,
        "newTargets": 0,
        "inputDigest": replay.trial.digest(archive),
        "maxError": error,
        "panels": panels,
        "groups": stats,
        "pass": all(
            v["vsLow"]["pass"] and v["vsUncertain"]["pass"] for v in panels.values()
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    torch.set_num_threads(1)
    replay.b.decoder.print_report(report(parser.parse_args().input))

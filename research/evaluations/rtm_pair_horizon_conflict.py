"""R900. Attribute the gain or cost of delaying a verified change during initial conflict."""

import json

import numpy as np
import rtm_pair_trust_wait as wait
import torch

trial, b = wait.trial, wait.b


def defer(r, t):
    conflict = np.where(t[:, None], r < 0.2, r > 0.8)
    return np.logical_and.accumulate(conflict, axis=1)


def panel(x, t, y, novel, ref):
    r, off, on, p = trial.choice.decode(x)
    q = np.where(t[:, None], on, off)
    delay = defer(r, t)
    for j in range(1, 8):
        altered = r.copy()
        altered[:, j:] = 1 - r[:, j:]
        np.testing.assert_array_equal(delay[:, :j], defer(altered, t)[:, :j])
    raw = (y - p) ** 2
    verified = (y - q) ** 2
    delayed = np.where(delay, raw, verified)
    penalty = -((q - p) ** 2)
    cross = -2 * (q - p) * (y - q)
    effects = {}
    for name, first in trial.choice.scores(x[:, 0], {}).items():
        if name == "uniform":
            continue
        weights = trial.choice.selection.allocate(first.reshape(4, 32)).reshape(128, 1)
        immediate = raw + weights * (verified - raw)
        np.testing.assert_allclose(immediate.mean(), ref[name], atol=1e-12, rtol=0)
        postponed = raw + weights * (delayed - raw)
        diff = immediate - postponed
        a = weights * delay * penalty
        c = weights * delay * cross
        error = float(np.abs(a + c - diff).max())
        assert error < 1e-12
        summary = wait.primary.compare(diff, novel)
        effects[name] = {
            "selectedConflict": float((weights[:, 0] * delay[:, 0]).sum()),
            "postponedCount": float((weights * delay).sum()),
            "brier": float(postponed.mean()),
            "immediate": float(immediate.mean()),
            "penalty": float(a.mean()),
            "residual": float(c.mean()),
            "maxError": error,
            "gain": summary,
            "pass": summary["mean"] >= 0.0005
            and summary["bounds"][0] > 0
            and summary["novel"] >= 0,
        }
    return effects


def report():
    x, t, y, novel, _ = wait.history()
    refs = json.loads((trial.ROOT / "rtm-autoresearch-892-wait.json").read_bytes())[
        "panels"
    ]
    panels = {
        k: panel(x[i], t[i], y[i], novel[i], refs[k]["brier"])
        for i, k in enumerate(wait.error.names)
    }
    return {
        "run": 900,
        "newTargets": 0,
        "heldTargets": 3072,
        "simulatedNotices": True,
        "panels": panels,
        "pass": {
            k: all(row[k]["pass"] for row in panels.values()) for k in panels["827"]
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())

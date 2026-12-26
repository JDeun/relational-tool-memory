"""R902. Exact selection bias for a hindsight-selected gap under calibrated independent outcomes."""

import json
from itertools import product

import numpy as np
import rtm_pair_temporary_gap as gap
import torch

trial, b = gap.trial, gap.b
BITS = np.asarray(list(product([0, 1], repeat=8)), dtype=float)
RESUME = np.asarray([a < end < 8 for a, end in gap.INTERVALS])


def integrate(off, q):
    weights = np.where(BITS, q[:, None, :], 1 - q[:, None, :]).prod(-1)
    np.testing.assert_allclose(weights.sum(-1), 1, atol=1e-12, rtol=0)
    gains = (q[:, None, :] - BITS) ** 2 - (off[:, None, :] - BITS) ** 2
    values = gains @ gap.MASKS.T
    average = (weights[..., None] * values).sum(1)
    exact = -((q - off) ** 2) @ gap.MASKS.T
    error = float(np.abs(average - exact).max())
    assert error <= 1e-12 and average.max() <= 1e-12
    best = values.argmax(-1)
    benefit = (weights * values.max(-1)).sum(-1) / 8
    changed = (weights * (best > 0)).sum(-1)
    resumed = (weights * RESUME[best]).sum(-1)
    return benefit, changed, resumed, error


def assess(off, on, t, y, previous):
    q = np.where(t[:, None], on, off)
    expectation, changed, resumed, rounding = integrate(off, q)
    gain = ((q - y) ** 2 - (off - y) ** 2) @ gap.MASKS.T
    observed = gain.max(-1) / 8
    np.testing.assert_allclose(
        previous["gainOneGap"], observed.mean(), atol=1e-12, rtol=0
    )
    blocks = (observed - expectation).reshape(4, 4, 8).mean(-1)
    bounds = trial.choice.selection.audit.bootstrap(blocks)
    return {
        "observed": float(observed.mean()),
        "null": float(expectation.mean()),
        "expectedWithheld": float(changed.sum()),
        "expectedResumed": float(resumed.sum()),
        "maxError": rounding,
        "blocks": blocks.tolist(),
        "difference": float(blocks.mean()),
        "bounds": bounds,
        "pass": bool(blocks.mean() >= 0.001 and bounds[0] > 0),
    }


def report():
    x, t, y = gap.error.data()
    _, off, on, _ = trial.choice.decode(x)
    past = json.loads((trial.ROOT / "rtm-autoresearch-901-gap.json").read_bytes())
    panels = {
        k: assess(off[i], on[i], t[i], y[i], past["panels"][k])
        for i, k in enumerate(gap.error.names)
    }
    return {
        "run": 902,
        "heldTargets": 3072,
        "newTargets": 0,
        "conditionalIndependenceAssumed": True,
        "panels": panels,
        "pass": all(v["pass"] for v in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())

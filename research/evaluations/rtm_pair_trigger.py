"""R858. Verify on an observed crossing, with a time- and count-matched control."""

import json

import numpy as np
import rtm_pair_temporal as temporal
import torch

ROOT = temporal.ROOT


def triggers(r, threshold):
    high = r > 0.5
    count = np.cumsum(high[:, :, 1:] != high[:, :, :-1], axis=-1)
    active = count >= threshold
    event = np.diff(active.astype(int), axis=-1, prepend=0)
    assert np.all(event >= 0) and np.all(event.sum(-1) <= 1)
    return active, event


def assess(x, truth, y, novel):
    r, off, on, _ = np.moveaxis(x, -1, 0)

    def loss(w):
        return (off[:, :, 1:] + w * (on[:, :, 1:] - off[:, :, 1:]) - y[:, :, 1:]) ** 2

    base = loss(r[:, :, 1:])
    full = loss(truth)
    methods = {}
    for k in (1, 2):
        active, event = triggers(r, k)
        budget = event.sum(1)
        prob = budget.cumsum(-1)[:, None, :] / 32
        assert np.all(prob <= 1) and np.all(prob >= 0)
        np.testing.assert_array_equal(prob, active.mean(1, keepdims=True))
        masked = np.where(active, truth, r[:, :, 1:])
        actual = loss(masked)
        uniform = base + prob * (full - base)
        np.testing.assert_array_equal(actual, np.where(active, full, base))
        blocks = (uniform - actual).reshape(4, 4, -1).mean(-1)
        bounds = temporal.trust.audit.second.audit.bootstrap(blocks)
        n = int(event.sum())
        vs_none = float((base - actual).mean())
        vs_uniform = float(blocks.mean())
        unseen = float((base - actual)[novel].mean())
        passed = vs_none >= 0.0005 and vs_uniform >= 0.0002 and bounds[0] > 0 and unseen >= 0
        methods[str(k)] = {
            "checks": n,
            "byFamilyAndTime": budget.tolist(),
            "brier": float(actual.mean()),
            "uniform": float(uniform.mean()),
            "vsNone": vs_none,
            "vsUniform": vs_uniform,
            "bounds": bounds,
            "novelVsNone": unseen,
            "perCheck": float((base - actual).sum() / n) if n else None,
            "pass": passed,
        }
    return {"none": float(base.mean()), "full": float(full.mean()), "methods": methods}


if __name__ == "__main__":
    torch.set_num_threads(1)
    x, truth, y, novel = temporal.inputs()
    result = assess(x[4:], truth[4:], y, novel)
    ref = json.loads((ROOT / "rtm-autoresearch-857-reactivation.json").read_bytes())
    assert result["none"] == ref["brier"]["current"] and result["full"] == ref["brier"]["verified"]
    temporal.b.decoder.print_report({"run": 858, "newTargets": 0, "heldTargets": 896, **result})

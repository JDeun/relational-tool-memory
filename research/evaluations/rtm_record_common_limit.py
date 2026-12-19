"""R1021. Value of common action before change can be distinguished from fault."""

import numpy as np
import rtm_record_change_limit as prior
import torch


def project(a, b, y):
    d = b - a
    return np.clip(np.divide(y - a, d, out=np.zeros_like(a), where=d != 0), 0, 1)


def evaluate(p, y, phase, visible, best):
    a, b = p["apply"], p["ignore"]
    changed = phase == 1
    active = changed | (phase == 2)
    early = active & ~visible[..., None, :]
    late = changed & ~early
    np.testing.assert_array_equal(early[..., 0, :], early[..., 1, :])

    def fit(mask):
        return prior.analyze(mask, p, best, y, phase)["optimal"]["discount"]

    rates = {
        "unresolved": fit(early),
        "laterChange": fit(late),
        "both": fit(active),
        "change": fit(changed),
    }
    mean = y.mean(-2, keepdims=True)
    free = np.where(early, project(a, b, mean), project(a, b, y)) * active
    choices = {
        "wait": rates["laterChange"] * late,
        "twoStages": rates["unresolved"] * early + rates["laterChange"] * late,
        "both": rates["both"] * active,
        "perfect": rates["change"] * changed,
        "free": free,
    }
    results = {}
    for k, w in choices.items():
        pred = a + w * (b - a)
        if k != "perfect":
            np.testing.assert_allclose(
                pred[..., 0, :][~visible], pred[..., 1, :][~visible], atol=1e-12, rtol=0
            )
        err = (pred - y) ** 2
        gain = (a - y) ** 2 - err
        results[k] = {
            "vsApply": float(gain.mean()),
            "vsBest": float(((p[best] - y) ** 2 - err).mean()),
            "rule": float(gain[changed].mean()),
            "fault": float(gain[phase == 2].mean()),
            "before": float(np.where(early, gain, 0).mean()),
            "after": float(np.where(~early, gain, 0).mean()),
        }
    for larger, smaller in (
        ("twoStages", "wait"),
        ("free", "both"),
        ("free", "twoStages"),
    ):
        assert results[larger]["vsBest"] >= results[smaller]["vsBest"] - 1e-12
    return {"rates": rates, "results": results}


def report():
    _, p, _, _, _, y, phase, ref = prior.limit.inputs()
    best = min(ref["brier"], key=ref["brier"].get)
    _, visible = prior.cal.reuse.paired.gap.visibility(phase)
    return {
        "run": 1021,
        "heldTargets": 8192,
        "newTargets": 0,
        "source": ref["forecasts"],
        "best": best,
        "diagnosticOnly": True,
        **evaluate(p, y, phase, visible, best),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    prior.limit.b.decoder.print_report(report())

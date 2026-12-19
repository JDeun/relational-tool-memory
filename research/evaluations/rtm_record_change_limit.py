"""R1020. Hindsight value of full and partial exclusion under true changes."""

import numpy as np
import rtm_record_return_limit as limit
import torch

cal = limit.cal


def analyze(mask, p, best, y, phase):
    keep = p["apply"]
    d = np.where(mask, p["ignore"] - keep, 0.0)
    t = y - keep
    num = float((d * t).sum())
    den = float((d * d).sum())
    optimum = float(np.clip(num / den, 0, 1)) if den else 0.0
    result = {}
    for name, a in (("exclude", 1.0), ("optimal", optimum)):
        e = (y - keep - a * d) ** 2
        gain = (keep - y) ** 2 - e
        np.testing.assert_allclose(
            gain.sum(), 2 * a * num - a * a * den, atol=1e-11, rtol=0
        )
        assert not gain[~mask].any()
        result[name] = {
            "discount": a,
            "support": int(mask.sum()),
            "vsApply": float(gain.mean()),
            "vsBest": float(((p[best] - y) ** 2 - e).mean()),
            "byPhase": [float(gain[phase == i].mean()) for i in range(5)],
        }
    assert (
        result["optimal"]["vsApply"] >= max(0.0, result["exclude"]["vsApply"]) - 1e-12
    )
    return result


def report():
    _, p, _, _, _, y, phase, prior = limit.inputs()
    best = min(prior["brier"], key=prior["brier"].get)
    _, visible = cal.reuse.paired.gap.visibility(phase)
    mask = phase == 1
    restricted = mask & visible[..., None, :]
    return {
        "run": 1020,
        "source": prior["forecasts"],
        "best": best,
        "diagnosticOnly": True,
        "heldTargets": 8192,
        "newTargets": 0,
        "perfect": analyze(mask, p, best, y, phase),
        "revealed": analyze(restricted, p, best, y, phase),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    limit.b.decoder.print_report(report())

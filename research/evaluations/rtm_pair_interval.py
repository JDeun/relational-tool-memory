"""R882. Certify shared, continuous evidence-strength optima with interval bounds."""

import numpy as np
import rtm_pair_strength as strength
import torch


def bounds(x, y, n=2048):
    assert n % 2 == 0 and n > 0 and np.isin(y, [0, 1]).all()
    a = np.linspace(0, 2, n + 1)[:, None, None]
    p = strength.forecast(x, a)
    losses = (p - y) ** 2
    attainable = losses.mean(-1).min(0)
    optimistic = np.minimum(losses[:-1], losses[1:]).mean(-1).min(0)
    baseline = losses[n // 2].mean(-1)
    assert np.all(optimistic <= attainable + 1e-12) and np.all(attainable <= baseline + 1e-12)
    return baseline - attainable, baseline - optimistic


def assess(x, y):
    lo, hi = bounds(x, y)
    lower, upper = map(float, (lo.mean(), hi.mean()))
    return {
        "gainLower": lower,
        "gainUpper": upper,
        "gap": upper - lower,
        "close": upper < 0.001,
        "precise": upper - lower < 0.00001,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    x, y = strength.worlds.data()[-2:]
    panels = {k: assess(x[i], y[i]) for i, k in enumerate(("827", "848"))}
    strength.worlds.b.decoder.print_report(
        {
            "run": 882,
            "newTargets": 0,
            "heldTargets": 2048,
            "simulated": True,
            "usesHeldLabels": True,
            "intervals": 2048,
            "panels": panels,
        }
    )

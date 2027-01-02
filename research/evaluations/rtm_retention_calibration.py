"""R968. Test if context-dependent monotone calibration is enough."""

import numpy as np
import rtm_monotone_limit as iso
import rtm_retention_onset as onset
import torch

trial, score = onset.trial, onset.score


def fit(q, d, t, context, test_q, test_context):
    held = np.zeros_like(test_q)
    optimal = np.zeros_like(q)
    slack = 0.0
    for label in np.unique(context):
        use = context == label
        values, gap = iso.solve(q[use], d[use], t[use])
        optimal[use] = values
        slack += float(use.mean()) * gap
        knots, first = np.unique(q[use], return_index=True)
        chosen = test_context == label
        held[chosen] = np.interp(test_q[chosen], knots, values[first])
    return optimal, slack, held


def analyze(q, d, t, context, indices):
    opt, gap, _ = fit(q, d, t, context, q, context)
    predictions = np.zeros_like(q)
    for i in (0, 1):
        j = 1 - i
        _, _, predictions[j] = fit(q[i], d[i], t[i], context[i], q[j], context[j])
    assert gap < 1e-12 and 0 <= predictions.min() <= predictions.max() <= 1
    hindsight = float((t * t - (t - d * opt) ** 2).mean()) + gap
    changes = t * t - (t - d * predictions) ** 2
    held = score.describe(changes, np.ones_like(q, bool), indices)
    assert hindsight + 1e-12 >= max(0.0, float((t * t - (t - d * q) ** 2).mean()))
    return {
        "upper": hindsight,
        "gap": gap,
        "crossBlock": held,
        "pass": score.uniform(held) and min(held["blocks"]) >= 0.0005,
        "belowMargin": hindsight < 0.0005,
    }


def report():
    iso.check()
    key, values, checked = onset.load_data()
    _, y, off, a, q, c = values
    d, t = a - off, a - y
    np.testing.assert_allclose(a - q * d, c, atol=1e-13, rtol=0)
    lag = np.zeros_like(q)
    lag[..., 1:] = q[..., :-1]
    sign = np.sign(q - lag).astype(int)
    assert checked.shape == q.shape and (checked.sum(-1) == 8).all()
    indices = (
        np.arange(2)[None, :, None, None],
        np.arange(4)[None, None, :, None],
        np.random.default_rng(94901).integers(8, size=(50000, 2, 4, 8)),
    )
    contexts = {
        "single": np.zeros_like(sign),
        "direction": sign,
        "directionAndReply": 2 * sign + checked,
    }
    results = {k: analyze(q, d, t, group, indices) for k, group in contexts.items()}
    free = float(np.maximum(t * t - (t - d) ** 2, 0).mean())
    limits = [0.0, *[r["upper"] for r in results.values()], free]
    assert np.min(np.diff(limits)) >= -1e-12
    return {
        "run": 968,
        "commitment": key,
        "newTargets": 0,
        "exhaustiveChecks": 128,
        "perTargetUpper": free,
        "results": results,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    trial.b.decoder.print_report(report())

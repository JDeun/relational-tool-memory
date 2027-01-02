"""Learn trust by proper scoring using all calibration outcomes."""

import json

import numpy as np
import rtm_repair_memodaydory_autumncreekjay as b
from rtm_repair_memodaydory_autumncreekjay import a, d, f

SEEDS = range(272701001, 272701009)


def train(samples):
    x, _, n, t, h, y = map(np.stack, zip(*samples, strict=True))
    soft = d.project(x, h, n, y)
    fixed = d.project(np.ones((len(x), 1)), h, n, y)
    # The table can also use the complete set of labels to correct its outputs.
    reg = b.regress(np.column_stack([np.ones(len(x)), x, t, h]), y - h)
    discrete = b.train(samples)
    return soft, fixed, reg, discrete


def correct(x, t, h, w):
    pred = np.maximum(0, h + np.r_[1.0, x, t, h] @ w)
    assert pred.sum() > 0
    return pred / pred.sum()


def predict(post, info, model):
    (x, _, n, t, h), (_, explicit, erase, rev) = d.views(post, info)
    soft, fixed, reg, discrete = model
    alpha = x @ soft
    beta = sum(x * soft)
    assert abs(alpha - beta) < 1e-11
    return {
        "memory": d.mix(alpha, h, n),
        "direct": (1 - beta) * h + beta * explicit,
        "analytic": h,
        "neural": n,
        "constant": d.mix(fixed[0], h, n),
        "mean": (h + n) / 2,
        "erased": d.mix(alpha, h, erase),
        "opposite": d.mix(alpha, h, rev),
        "table_product": t,
        "table_fit": d.mix(x @ discrete[1][2], t, h),
        "residual": correct(x, t, h, reg),
        "binary": b.route(x, n, h, discrete[0][0][0]),
    }


def batch(seed, idx, weights, model):
    return d.batch(seed, idx, weights, model, predict)


def study(seeds):
    weights, _ = f.develop(seeds[0] + 30000, 4)
    before = f.snapshot(weights)
    model = train(d.calibrate(seeds[0] + 40000, weights))
    check = [v.tobytes() for v in model[:3]]
    reports = [batch(s, i, weights, model) for i, s in enumerate(seeds)]
    assert before == f.snapshot(weights) and check == [v.tobytes() for v in model[:3]]
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [v.tolist() for v in model[:2]],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))

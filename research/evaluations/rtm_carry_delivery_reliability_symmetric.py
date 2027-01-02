"""R2029. Isolate sign utility from asymmetric step sizes on unanimous rows."""

import json
import sys

import numpy as np
import rtm_carry_delivery_reliability_coverage as coverage
import torch

reuse = coverage.reuse
change = coverage.router.ranges.change
REFERENCE = reuse.REFERENCE.with_name("rtm-autoresearch-2028-reliability-coverage.json")


def parts(signal, keep, state, y):
    z, a, b = np.moveaxis(state, -1, 0)
    sign = np.sign(signal)
    same = np.where((sign == sign[0]).all(0), sign[0], 0.0)
    d = change(z, same) * (b - a)
    flip = change(z, -same) * (b - a)
    t = np.sign(d) * np.minimum(abs(d), abs(flip))
    assert (abs(t) <= abs(d)).all() and (t * flip <= 0).all()

    def benefit(step):
        return (keep - y) ** 2 - (keep + step - y) ** 2

    linear = 2 * t * (y - keep)
    cost = t * t
    np.testing.assert_allclose(linear - cost, benefit(t), rtol=0, atol=1e-14)
    np.testing.assert_allclose(
        -cost, (benefit(t) + benefit(-t)) / 2, rtol=0, atol=1e-14
    )
    return {
        "original": benefit(d),
        "linear": linear,
        "cost": cost,
        "full": benefit(t),
        "half": benefit(0.5 * t),
        "difference": benefit(t) - benefit(d),
    }


def optimum(linear, cost):
    assert cost >= 0
    assert cost > 0 or linear == 0
    u = float(np.clip(linear / (2 * cost), 0.0, 1.0)) if cost > 0 else 0.0
    best = u * (linear - u * cost)
    assert best + 1e-14 >= max(0.0, linear - cost, linear * 0.5 - cost * 0.25)
    return {"scale": u, "upper": best}


def report(lock):
    assert reuse.trial.sha(REFERENCE) == lock
    old = json.loads(REFERENCE.read_text())
    assert reuse.trial.sha(coverage.REFERENCE) == old["source"]
    key = json.loads(coverage.REFERENCE.read_text())["source"]
    _, _, _, _, signal, keep, state = reuse.restore(key)
    y, masks = reuse.trial.trial.evidence()
    draws = reuse.trial.prior.paired.draws()
    rows = {}
    for j, name in enumerate(reuse.NAMES):
        values = parts(signal[:, j], keep, state, y)
        matrices = reuse.trial.trial.average(np.stack(list(values.values())), reuse.W)
        row = {}
        for k, v in zip(values, matrices, strict=True):
            row[k] = {
                "panels": v.mean((1, 2)).tolist(),
                "gain": reuse.trial.prior.paired.estimate(v, draws, masks["all"]),
            }
        np.testing.assert_allclose(
            row["original"]["panels"],
            old["rows"][name]["allAgree"]["panels"],
            rtol=0,
            atol=1e-13,
        )
        row["oracle"] = [
            optimum(l, c)
            for l, c in zip(row["linear"]["panels"], row["cost"]["panels"], strict=True)
        ]
        rows[name] = row
    r = rows["internal"]
    return {
        "run": 2029,
        "development": True,
        "source": lock,
        "newTargets": 0,
        "rows": rows,
        "predictionMet": r["difference"]["panels"][1] > 0
        and min(r["full"]["panels"]) < 0.0005,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))

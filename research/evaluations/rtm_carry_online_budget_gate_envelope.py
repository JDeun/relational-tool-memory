"""R5125. Can a single mixture after waiting match the learned gate?"""

import json
from decimal import Decimal, localcontext

import numpy as np
import rtm_carry_online_budget_wait_forecasts as gate

REG = "3124bcb3dc839255e8c5dd3ffd60fa6f91b2ecb5"
WAIT = "38481348d4092fa428cb67a37f27c15ebe8e5f758f5a7c359d05b8526550a2ba"
TOL = 1e-14


def allowed(poly, threshold):
    # g(x)=a+b*x-c*x*x, c >= 0. Intersect the superlevel set with [0,1].
    with localcontext() as ctx:
        ctx.prec = 64
        a, b, c = (Decimal.from_float(float(v)) for v in poly)
        a += Decimal.from_float(TOL) - Decimal.from_float(float(threshold))
        lo, hi = Decimal(0), Decimal(1)
        assert c >= 0
        if c == 0:
            if b > 0:
                lo = max(lo, -a / b)
            elif b < 0:
                hi = min(hi, -a / b)
            elif a < 0:
                return None
        else:
            d = b * b + 4 * c * a
            if d < 0:
                return None
            root = d.sqrt()
            lo = max(lo, (b - root) / (2 * c))
            hi = min(hi, (b + root) / (2 * c))
        return (lo, hi) if lo <= hi else None


def solve(keys, coeff, targets):
    limits = {}
    for k, p, y in zip(keys, coeff, targets, strict=True):
        interval = allowed(p, y)
        if interval is None:
            return {"feasible": False, "empty": k}
        limits[k] = interval
    left = max(keys, key=lambda k: limits[k][0])
    right = min(keys, key=lambda k: limits[k][1])
    lo, hi = limits[left][0], limits[right][1]
    result = {
        "feasible": lo <= hi,
        "lower": float(lo),
        "upper": float(hi),
        "left": left,
        "right": right,
    }
    if lo <= hi:
        mid = float((lo + hi) / 2)
        slack = coeff @ np.array([1, mid, -(mid**2)]) - targets
        assert slack.min() >= -TOL - 1e-17
        result.update(witness=mid, minimumSlack=float(slack.min()))
    return result


def panel(i, record):
    src = gate.fit.data.path(i)
    assert gate.pred.sha(src) == record["hash"]
    with np.load(src) as z:
        rows, key = z["group"].T
        use = z["common"][rows, 2:4].astype(bool).any(1)
        key = key[use]
        b = z["b"][use][:, [3, 5]]
        c = z["c"][use][:, [3, 5]][:, :, [3, 5]]
        assert tuple(z["actions"][[3, 5]]) == ("outcome", "odds")
    origin = np.array([1.0, 0.0])
    direction = np.array([-1.0, 1.0])
    terms = np.column_stack(
        (
            b @ origin - (origin @ c @ origin),
            b @ direction - origin @ c @ direction - direction @ c @ origin,
            direction @ c @ direction,
        )
    )
    coeff = np.zeros((24, 3))
    np.add.at(coeff, key, terms)
    assert coeff[:, 2].min() >= 0
    peak = 0.0
    for x in np.linspace(0, 1, 257):
        weights = np.array([1 - x, x])
        g = weights[0] * b[:, 0] + weights[1] * b[:, 1] - (weights @ c @ weights)
        actual = np.bincount(key, g, minlength=24)
        expected = coeff @ np.array([1, x, -x * x])
        peak = max(peak, float(abs(expected - actual).max()))
    assert peak < 1e-12
    return coeff, peak


def report():
    path = gate.fit.t.path("5055-gate-wait.json")
    assert gate.pred.sha(path) == WAIT and gate.pred.sha(gate.WEIGHTS) == gate.LOCK
    ref = json.loads(path.read_text())
    doc = json.loads(gate.WEIGHTS.read_text())
    keys = doc["keys"]
    assert keys == ref["keys"]
    coeff, errors = zip(
        *(panel(i, record) for i, record in enumerate(doc["checks"]["items"])),
        strict=True,
    )
    means = np.stack(coeff).reshape(2, 4, 24, 3).mean(1).reshape(48, 3)
    mask = np.array([k.endswith("/all") for k in keys])
    assert mask.sum() == 8
    results = {}
    end = 0.0
    for arm in gate.CANDIDATES:
        source = ref["scores"]["observed"]["5052/" + arm]
        for x, name in enumerate(["wait/outcome", "wait/odds"]):
            end = max(
                end, float(abs(means @ np.array([1, x, -x * x]) - source[name]).max())
            )
        assert end < 1e-12
        target = np.array(doc["scores"][arm]["internal"]["means"])
        floor = target.copy()
        floor[~mask] = target[~mask].min()
        avg = np.vstack([means[mask].mean(0), means[~mask]])
        bounds = np.r_[target[mask].mean(), floor[~mask]]
        results[arm] = {
            "average": solve(["average", *np.array(keys)[~mask].tolist()], avg, bounds),
            "whole": solve(keys, means, floor),
            "all": solve(keys, means, target),
        }
    return {
        "run": 5125,
        "registration": REG,
        "gate": gate.LOCK,
        "wait": WAIT,
        "keys": keys,
        "coefficients": means.tolist(),
        "gridMax": max(errors),
        "endpointMax": end,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))

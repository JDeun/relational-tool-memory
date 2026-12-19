"""R1591. Expected squared loss after random cause errors, before seeing outcomes."""

import json

import numpy as np
import rtm_carry_oracle_score as prior
import torch

LOCK = "95284c567535ffebac2a8ab99be1eaed84cbb86905f8cf19c7298e3f7637a63a"


def optimum(params, r, *, fixed=False):
    linear, quad = params[0] * (1 - r) + params[1] * r
    assert quad >= 0
    a = (
        1.0
        if fixed or (quad == 0 and linear > 0)
        else float(np.clip(linear / (2 * quad), 0, 1))
        if quad
        else 0.0
    )
    return float(a * (linear - quad * a)), a


def threshold(params, target, fixed):
    if optimum(params, 0, fixed=fixed)[0] >= target:
        return 0.0
    if optimum(params, 1, fixed=fixed)[0] < target:
        return None
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if optimum(params, mid, fixed=fixed)[0] < target:
            lo = mid
        else:
            hi = mid
    return hi


def describe(params, cost):
    wrong, right = [optimum(params, r, fixed=True)[0] for r in (0, 1)]
    assert wrong < 0 < right
    ratio = -wrong / (right - wrong)
    assert abs(optimum(params, ratio, fixed=True)[0]) < 1e-12
    gain, alpha = optimum(params, 1)
    row = {
        "coefficients": params.tolist(),
        "fullBreakEven": ratio,
        "fullGain": right,
        "reversedGain": wrong,
        "optimalAlpha": alpha,
        "optimalGain": gain,
    }
    if cost is not None:
        row.update(
            {
                "target": cost,
                "fullRequired": threshold(params, cost, True),
                "optimalRequired": threshold(params, cost, False),
                "bestMargin": gain - cost + 0.0005,
            }
        )
    return row


def report():
    path = prior.root / "rtm-autoresearch-1590-cause.json"
    assert prior.b.decoder.sha256_file(path) == LOCK
    old = json.loads(path.read_bytes())
    doc = prior.b.fresh.read(prior.study.PATH)
    assert prior.study.timing.digest(doc) == prior.LOCK
    base, changed, fault = np.moveaxis(np.array(doc["predictions"]), -1, 0)
    _, _, _, y, phase, _ = prior.direct.load()
    good = np.where(phase == 1, changed, np.where(phase == 2, fault, base))
    bad = np.where(phase == 1, fault, np.where(phase == 2, changed, base))
    delta = np.stack((bad - base, good - base), 1)
    params = np.stack((2 * delta * (y - base)[:, None], delta**2), -1).mean((2, 3))
    results = {}
    for i, k in enumerate(prior.direct.phases.IDS):
        correct = old["results"]["correct"]["panels"][k]
        cost = 0.0005 + correct["vsRemoved"] - min(correct["vsBest"].values())
        assert cost > 0
        d = describe(params[i], cost)
        assert abs(d["fullGain"] - correct["vsRemoved"]) < 1e-12
        assert (
            abs(
                d["reversedGain"] - old["results"]["reversed"]["panels"][k]["vsRemoved"]
            )
            < 1e-12
        )
        _, a = optimum(np.delete(params, i, axis=0).mean(0), 1)
        gain = float(
            ((base[i] - y[i]) ** 2 - (base[i] + a * delta[i, 1] - y[i]) ** 2).mean()
        )
        results[k] = d | {"transferAlpha": a, "transferMargin": gain - cost + 0.0005}
    for r in (0, 0.5, 0.85, 1):
        for i, p in enumerate(params):
            gain, alpha = optimum(p, r)
            ref = 0.0
            for weight, d in zip((1 - r, r), delta[i], strict=True):
                ref += (
                    weight
                    * ((base[i] - y[i]) ** 2 - (base[i] + alpha * d - y[i]) ** 2).mean()
                )
            assert abs(ref - gain) < 1e-12
    return {
        "run": 1591,
        "parent": LOCK,
        "newTargets": 0,
        "heldTargets": y.size,
        "overall": describe(params.mean(0), None),
        "panels": results,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    prior.b.decoder.print_report(report())

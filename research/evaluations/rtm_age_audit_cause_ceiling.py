"""R1558. Exact endpoint choices for the two active causes on shared receipt paths."""

import argparse
from fractions import Fraction

import numpy as np
import rtm_age_audit_cause_score as evaluation
import rtm_age_audit_channel_ceiling as cap
import torch

LIMITS = (1, 2, 4, 8, None)


def optimal(z, target, k):
    # For odds multiplier n/d, active positive mass becomes
    # (C+F) (d*C1+n*F1)/(d*C+n*F).
    base = sum(row[1] for row in z)
    c, f = map(sum, z[1:3])
    if k == 1 or not (c and f):
        return min(base, 1)
    high = z[2][1] * c > z[1][1] * f
    n, d = (k, 1) if k else (1, 0)
    if high != bool(target):
        n, d = d, n
    return min(
        1, z[0][1] + z[3][1] + (c + f) * (d * z[1][1] + n * z[2][1]) / (d * c + n * f)
    )


def as_fraction(x):
    return Fraction(float(x))


def costs(states, q, y, steps):
    assert q.shape == (*y.shape, 2) and states.shape == (*q.shape, 4, 2)
    out = np.zeros((len(LIMITS), *q.shape), dtype=np.int64)
    for i, t in np.ndindex(y.shape):
        target = int(y[i, t])
        assert target in (0, 1)
        paths = [
            [[as_fraction(x) for x in row] for row in branch] for branch in states[i, t]
        ]
        weights = list(map(as_fraction, q[i, t]))
        for j, k in enumerate(LIMITS):
            if t < steps[i] and j:
                out[j, i, t] = out[0, i, t]
                continue
            preds = [optimal(z, target, k) for z in paths]
            for b, w in enumerate(weights):
                err = w * preds[b] + (1 - w) * preds[1 - b] - target
                loss = cap.UNIT * err**2
                out[j, i, t, b] = loss.numerator // loss.denominator
    assert (out[1:] <= out[:-1]).all()
    return out


def run(lock):
    p, y, _, _, t, _, _, _, _, bits, block = evaluation.assemble(lock)
    old = evaluation.grader.read(evaluation.study.PATH, lock)
    q = np.asarray(old["belief"]["internal"])
    z = np.asarray(block["states"])
    ordered = np.where(bits[:, None, None, None, None] == 0, z, z[:, :, ::-1])
    low = costs(ordered, evaluation.prior.score.orient(q, bits), y, t)
    upper = {k: cap.upward(v, y) for k, v in p.items()}
    diff = upper["causeOff"] - low[0]
    assert abs(diff).max() <= 8
    margin = upper["internal"] - low[3]
    assert margin.min() >= -8
    results = {}
    for k, v in zip(LIMITS, low, strict=True):
        results[str(k or "unrestricted")] = {
            name: {
                key: cap.report((u - v)[sl])
                for key, u in upper.items()
                if key != "internal"
            }
            for name, sl in (("usual", slice(64)), ("shifted", slice(64, 128)))
        }
    return {
        "run": 1558,
        "forecasts": lock,
        "states": evaluation.study.STATES,
        "newTargets": 0,
        "bounds": results,
        "identityMaxUnits": int(abs(diff).max()),
        "minMarginUnits": int(margin.min()),
        "denominator": str(4096 * cap.UNIT),
        "uniformDenominator": str(16 * 4096 * cap.UNIT),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lock")
    torch.set_num_threads(1)
    evaluation.seal.b.decoder.print_report(run(parser.parse_args().lock))

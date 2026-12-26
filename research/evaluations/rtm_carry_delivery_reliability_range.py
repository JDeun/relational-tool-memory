"""R2016. Upper-bound all sign-preserving monotone score calibrations."""

import json
import sys

import numpy as np
import rtm_carry_delivery_reliability_trial as study
import torch

SCALES = (1, 10, 100, 1000, 10000)
PRIMARY = study.model.PATH.with_name("rtm-autoresearch-2015-reliability-trial.json")


def change(z, signal):
    d = np.expm1(signal)
    return z * (1 - z) * d / (1 + z * d)


def upper(z, diff, residual, sign, t0, t1):
    l = z + change(z, sign * t0)
    r = z + change(z, sign * t1)
    a = 2 * (residual - diff * (l - z)) * diff * sign
    b = 2 * (residual - diff * (r - z)) * diff * sign
    g0, g1 = l * (1 - l), r * (1 - r)
    hi = np.where((l - 0.5) * (r - 0.5) <= 0, 0.25, np.maximum(g0, g1))
    lo = np.minimum(g0, g1)
    m = np.maximum(a, b)
    return np.where(m > 0, hi, lo) * m


def envelope(score, state, keep, y, w, n=64):
    assert score.shape == keep.shape == y.shape == w.shape
    assert (w >= 0).all() and np.isin(y, [0, 1]).all() and n > 0
    z, a, b = state.T
    diff = b - a
    residual = y - keep

    def gain(signal):
        d = change(z, signal) * diff
        return w * (2 * d * residual - d * d)

    free = float(gain(np.sign(score)).clip(min=0).sum())
    by_sign = []
    for sign in (-1, 1):
        idx = np.flatnonzero(score * sign > 0)
        order = idx[np.argsort(-np.abs(score[idx]), kind="stable")]
        if not len(order):
            by_sign.append(0.0)
            continue
        ends = np.r_[score[order][:-1] != score[order][1:], True]
        args = (z[order], diff[order], residual[order], sign)
        val = 0.0
        weight = w[order]
        for j in range(n):
            hi = weight * upper(*args, j / n, (j + 1) / n)
            val += max(0.0, float(hi.cumsum()[ends].max())) / n
        by_sign.append(val)
    bound = min(free, sum(by_sign))
    scales = [float(gain(np.tanh(score * k)).sum()) for k in SCALES]
    assert max(scales) <= bound + 1e-12
    return {"signOnly": free, "envelope": by_sign, "bound": bound, "gains": scales}


def report(lock):
    assert study.sha(PRIMARY) == lock
    prev = json.loads(PRIMARY.read_text())
    pred, scores = study.restore(prev["source"])
    y, _ = study.trial.evidence()
    y = np.broadcast_to(y, pred.shape[1:])
    with np.load(study.model.source.PATH, allow_pickle=False) as f:
        state = f["test_state"]
    w = np.broadcast_to(study.prior.WEIGHTS["mixture"][None, :, None] / 8192, y.shape)
    rows = {}
    for i, name in enumerate(study.model.KINDS):
        result = []
        for j in range(3):
            ix = slice(j * 128, j * 128 + 128)
            r = envelope(
                scores[i, ix].ravel(),
                state[ix].reshape(-1, 3),
                pred[-1, ix].ravel(),
                y[ix].ravel(),
                w[ix].ravel(),
            )
            gain = prev["panels"][j]["gains"]
            actual = gain["keep"]["mean"] - (gain[name]["mean"] if i else 0.0)
            assert abs(r["gains"][0] - actual) < 1e-12
            result.append(r)
        rows[name] = result
    return {
        "run": 2016,
        "source": lock,
        "scales": list(SCALES),
        "development": True,
        "newTargets": 0,
        "rows": rows,
        "predictionMet": min(v["bound"] for v in rows["internal"]) < 0.0005,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), allow_nan=False, sort_keys=True, indent=2))

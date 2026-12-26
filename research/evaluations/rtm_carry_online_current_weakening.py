"""R2224–2225. Exact conditional sensitivity of the negative calibration branch."""

import math
import sys

import numpy as np
import rtm_carry_online_current_asymmetric_freeze as freeze
import torch

trial = freeze.trial
scalar = trial.scalar
PATH = trial.PATH.with_name("rtm-autoresearch-2225-weakening.npz")


def coefficients(q, d, y):
    assert np.all((q - d >= -1e-15) & (q - d <= 1 + 1e-15))
    linear = (2 * (q - y[:, None]) * d).sum(-1) @ scalar.WEIGHT
    square = (d * d).sum(-1) @ scalar.WEIGHT
    return linear, square


def strength(linear, square):
    return np.clip(
        np.divide(
            linear, 2 * square, out=np.zeros_like(linear, dtype=float), where=square > 0
        ),
        0,
        1,
    )


def minimum_exclusions(linear):
    # For any fixed number removed, this prefix maximizes the remaining slope.
    ordered = np.sort(linear)
    for k in range(len(ordered)):
        if math.fsum(ordered[k:]) > 0:
            return k
    return -1


def stats(q, d, y):
    linear, square = coefficients(q, d, y)
    idx = np.arange(len(y))
    leave = []
    for i in idx:
        keep = idx != i
        a = strength(linear[keep].sum(), square[keep].sum())
        z = scalar.terms(q, d, y, np.broadcast_to(keep[:, None], y.shape))
        direct = trial.optimum(z, -1)[0]
        np.testing.assert_allclose(a, direct, rtol=0, atol=1e-11)
        leave.append(float(a))
    return linear, square, leave, minimum_exclusions(linear)


def prepare(lock):
    doc = trial.base.data.load(scalar.LOCK)
    strengths = freeze.weights(doc, lock)
    use = doc["use"]
    q, d = scalar.inputs(doc, "")
    y = trial.base.data.trial.inputs.pair.base.training_targets().numpy()
    with np.load(trial.PATH) as f:
        raw = f["raw"]
    negative = np.zeros((6, *use.shape), bool)
    negative[:, use] = raw[..., 0] < raw[..., 1]
    negative[:, doc["x"][..., 1, 6] == 0] = False
    linear, square, leave, removed = map(
        np.asarray, zip(*(stats(q, d * m, y) for m in negative), strict=True)
    )
    np.testing.assert_allclose(
        strength(linear.sum(-1), square.sum(-1)), strengths[:, 1], atol=1e-11, rtol=0
    )
    return {
        "source": np.array(lock),
        "names": np.array(trial.NAMES),
        "linear": linear,
        "square": square,
        "leave": leave,
        "removed": removed,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    trial.model.save(PATH, prepare(sys.argv[1]))

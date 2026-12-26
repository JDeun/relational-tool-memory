"""R2198–2199. Exact piecewise quadratic Brier optimization for one coefficient."""

import itertools

import numpy as np
import rtm_carry_online_current_postcheck_score as previous
import torch

model = previous.model
data = previous.data
LOCK = "6c4420997a313e229b58b5f3ac0106350ea53df6665ec9bc0f47af2104cbd005"
PATH = data.PATH.with_name("rtm-autoresearch-2199-scalar.npz")
WEIGHT = previous.review.select.WEIGHT


def inputs(doc, key):
    q = doc[key + "keep"]
    change = np.where(doc[key + "use"], q - doc[key + "base"], 0.0)
    return q, change


def terms(q, d, y, mask):
    """Return only nonzero terms. Normalize by every request, including no-ops."""
    assert mask.shape == y.shape == (len(q), 64) and mask.any()
    i, j, t = np.nonzero((d != 0) & mask[:, None])
    return q[i, j, t], d[i, j, t], y[i, t], WEIGHT[j] / mask.sum()


def knots(z):
    q, d, _, _ = z
    # q-d is always the valid no-review forecast, so clipping starts only at a>=0.
    assert (q >= 0).all() and (q <= 1).all()
    assert ((q - d) >= -1e-15).all() and ((q - d) <= 1 + 1e-15).all()
    cross = np.where(d > 0, 1 - q, -q) / d
    return np.unique(np.r_[-1.0, 0.0, cross[(cross > 0) & (cross < 1)], 1.0])


def value(z, a):
    q, d, y, w = z
    v = np.minimum(1 - q, np.maximum(-q, a * d))
    return float(np.sum(w * v * (v + 2 * (q - y))))


def quadratic(z, mid):
    # Delta in Brier relative to a=0, with coefficients in descending order.
    q, d, y, w = z
    high = q + mid * d >= 1
    low = q + mid * d <= 0
    free = ~(high | low)
    shift = np.where(high, 1.0 - q, np.where(low, -q, 0.0))
    return np.array(
        [
            np.sum(w * d * d * free),
            2 * np.sum(w * d * (q - y) * free),
            np.sum(w * shift * (shift + 2 * (q - y))),
        ]
    )


def optimum(z):
    points = knots(z)
    options = set(points)
    for a, b in itertools.pairwise(points):
        A, B, _ = quadratic(z, (a + b) / 2)
        if A > 0 and a < -B / (2 * A) < b:
            options.add(-B / (2 * A))
    v, _, a = min((value(z, r), abs(r), r) for r in options)
    return float(a), v


def prepare():
    doc = data.load(LOCK)
    y = data.trial.inputs.pair.base.training_targets().numpy()
    q, d = inputs(doc, "")
    mask = np.ones_like(y, bool)
    z = terms(q, d, y, mask)
    a, v = optimum(z)
    leave = np.array(
        [
            optimum(terms(q, d, y, mask & (np.arange(len(y)) != i)[:, None]))[0]
            for i in range(len(y))
        ]
    )
    qt, dt = inputs(doc, "test_")
    pred = np.clip(qt + a * dt, 0, 1)
    assert len(y) == 128 and pred.shape == (384, 9, 64)
    with np.load(data.trial.inputs.PATH) as f:
        assert (
            data.trial.inputs.twin.prior.prefix.audit(
                pred, f["test_steps"], f["test_flips"]
            )[1]
            < 1e-10
        )
    return {
        "source": np.array(LOCK),
        "coefficient": np.array(a),
        "gain": np.array(-v),
        "breaks": knots(z),
        "leave": leave,
        "forecast": pred,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare())

"""R3789-3793. Learn immediate and held interpolation back to the first forecast."""

import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_two_rates as dual
import torch

previous_prepare = dual.prepare


def output(seed):
    return (
        dual.train.ROOT
        / f"rtm-autoresearch-{3789 + dual.train.SEEDS.index(seed)}-fallback.npz"
    )


def prepare():
    (x, keep, _, _), locks, doc = previous_prepare()
    d, _ = dual.fit.inputs()
    u = d["arrival"][:5]
    v = d["nextStep"][:5]
    a = d["first"][:5]
    q = d["second"][:5]
    target = d["targets"][:5, None, :, None, :]
    weight = d["weight"][:5, :, 0]
    starts = []
    for i in range(5):
        with np.load(dual.base.calibration.past.output(i)) as f:
            starts.append(f["cross"][0])
    time = np.arange(64)
    live = time >= u[..., None]
    right = (v > u)[..., None] & (time >= v[..., None])
    immediate = (time == u[..., None]) | (right & (time == v[..., None]))
    s = np.where(live[:, None, :, None], np.stack(starts), 0.0)
    fixed = s + 0.8 * (q - s)
    delta = fixed - a
    assert not np.where(live[:, None, :, None], 0, delta).any()

    def combine(values):
        moments = np.empty((5, 2, 256, 2, 9, 2))
        for j, interval in enumerate((live & ~right, right)):
            for k, which in enumerate((immediate, ~immediate)):
                moments[:, :, :, j, :, k] = weight * (
                    values * (interval & which)[:, None, :, None]
                ).sum(-1)
        result = torch.from_numpy(moments.reshape(2560, 2, 9, 2))
        assert not result[~keep].any()
        return result

    b = combine(2 * (target - a) * delta)
    c = combine(delta**2)
    clock = np.maximum(u[..., None], np.where(time >= v[..., None], v[..., None], -1))
    current = live & (time == clock)
    np.testing.assert_array_equal(current, immediate)
    for pair in ((0, 0), (1, 1), (0, 1), (0.31, 0.87)):
        rate = np.where(current, *pair)[:, None, :, None]
        prediction = (1 - rate) * a + rate * (0.2 * s + 0.8 * q)
        np.testing.assert_allclose(a + rate * delta, prediction, rtol=0, atol=1e-15)
        direct = weight * ((target - a) ** 2 - (target - prediction) ** 2).sum(-1)
        test = torch.tensor(pair, dtype=torch.float64)
        calc = (b * test - c * test.square()).sum((1, 3))
        np.testing.assert_allclose(
            calc.numpy(), direct.reshape(2560, 9), rtol=0, atol=1e-14
        )
    return (x, keep, b, c), locks, doc


if __name__ == "__main__":
    torch.set_num_threads(4)
    with patch.object(dual, "prepare", prepare), patch.object(dual, "output", output):
        dual.run(sys.argv[1])

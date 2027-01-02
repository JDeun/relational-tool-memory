"""Check interpolation, separation and symmetry of delivered reply evaluation."""

import unittest

import numpy as np
import rtm_trust_receipt_transfer as t


class Transfer(unittest.TestCase):
    def test_interpolation(self):
        r = np.array([[[[0.0, 0.5, 1.0, 0.3], [0.4, 0.7, 0.8, 0.9]]]])
        p = np.zeros((1, 1, 4))
        q = np.ones_like(r)
        g = np.zeros_like(r, int)
        g[:, :, 1] = 3
        result = t.predict({0: ([0.25, 0.75], [0.25, 0.75])}, g, r, p, q)
        np.testing.assert_allclose(result, [[[[0.25, 0.5, 0.75, 0.3], [0, 0, 0, 0]]]])

    def test_branch_swap(self):
        rng = np.random.default_rng(1510)
        mass = rng.random((256, 64, 4))
        mass /= mass.sum(-1, keepdims=True)
        a = np.column_stack([np.full(256, 10), rng.integers(2, size=256)])
        raw = {
            "mass": mass,
            "base": rng.random((256, 64)),
            "conditional": rng.random((256, 64, 2, 2)),
            "flags": rng.random((256, 2)) > 0.5,
            "policies": {"k": a},
        }
        y = rng.integers(2, size=(8, 16, 64))

        def run():
            return t.transfer(raw, "k", slice(0, 8), y, steps=2)[0]

        before = run()
        raw["flags"][128:] = ~raw["flags"][128:]
        after = run()
        raw["conditional"][128:, 40:] = 0.5
        altered = run()
        for k, v in before.items():
            np.testing.assert_array_equal(v, after[k][:, :, ::-1])
            np.testing.assert_array_equal(v[..., :40], altered[k][:, :, ::-1, :40])
            np.testing.assert_array_equal(
                v[:, :, 0, :10].reshape(128, 10), raw["base"][128:, :10]
            )

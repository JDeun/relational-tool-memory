"""Check the pathwise ceiling and the shared-objective upper bound."""

import itertools
import unittest

import numpy as np
import rtm_carry_online_current_pool_ceiling as run


class Hindsight(unittest.TestCase):
    def test_exact_enumeration(self):
        rng = np.random.default_rng(257301)
        loss = rng.random((3, 2, 2, 5))
        masks = [np.ones((2, 5), bool), rng.random((2, 5)) < 0.6]
        w = np.array([0.3, 0.7])
        ref = np.array([0.4, 0.3])
        out = run.optimize(loss, masks, w, ref)
        gains = []
        for actions in itertools.product(range(3), repeat=4):
            a = np.array(actions).reshape(2, 2)
            rows = loss[a, *np.indices((2, 2))]
            risk = (rows * w[None, :, None]).sum(1)
            gains.append(ref - [risk[m].mean() for m in masks])
        gains = np.array(gains)
        axis = np.linspace(0.0, 1.0, 101)
        exact = (np.column_stack((axis, 1 - axis)) @ gains.T).max(1)
        np.testing.assert_allclose(out["once"]["curve"], exact, atol=1e-14, rtol=0)
        self.assertLessEqual(gains.min(1).max(), out["once"]["upper"] + 1e-14)

    def test_conflict(self):
        loss = np.array([[[[1.0, 0.0]]], [[[0.0, 1.0]]]])
        masks = [np.array([[1, 0]], bool), np.array([[0, 1]], bool)]
        out = run.optimize(loss, masks, np.ones(1), np.full(2, 0.4))
        self.assertAlmostEqual(out["once"]["upper"], -0.1)
        self.assertTrue(out["once"]["excluded"])
        self.assertFalse(out["perStep"]["excluded"])
        self.assertAlmostEqual(out["perStep"]["upper"], 0.4)

    def test_zero(self):
        out = run.optimize(
            np.zeros((2, 1, 1, 1)), [np.ones((1, 1), bool)] * 2, np.ones(1), np.zeros(2)
        )
        for k in ("once", "perStep"):
            self.assertFalse(out[k]["excluded"])
            self.assertEqual(out[k]["upper"], 0.0)


if __name__ == "__main__":
    unittest.main()

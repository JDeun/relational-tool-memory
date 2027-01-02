import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_pair_stop as rule


class TestStop(unittest.TestCase):
    def test_indifference(self):
        stop = rule.MASK.astype(float) * 0.25
        hit = stop * 2
        _, act, _ = rule.solve(stop, hit, price=0.0)
        self.assertFalse(act.any())
        stop[8] = 0.05
        _, act, _ = rule.solve(stop, hit, price=0.02, length=np.array([1]))
        self.assertTrue(act[0, :8][rule.MASK[:8]].all())
        self.assertFalse(act[0, -1].any())
        with self.assertRaises(ValueError):
            rule.solve(stop, hit, price=-0.01)

    def test_coin(self):
        points = rule.support(np.array([0.5]), np.array([1.0]))
        stop, hit, _root, p = rule.terminal(points)
        np.testing.assert_allclose(stop[rule.MASK], 0.1928)
        np.testing.assert_allclose(hit[rule.MASK], 0.5)
        self.assertFalse(rule.solve(stop, hit)[1].any())
        np.testing.assert_allclose(p["p9"], 0.5)
        np.testing.assert_allclose(
            rule.conditional(p, np.array([0.5]))[..., 3].mean(-1), 0.1928
        )

    def test_paths(self):
        act = np.zeros((2, 9, 9, 13), bool)
        act[0, 0, :, :5] = True
        act[1, 0, :, 0] = True
        w = rule.forward(act, np.array([0.25, 0.75]))
        np.testing.assert_allclose(w[0, :, :, 1].sum((-1, -2)), 1.0)
        np.testing.assert_allclose(
            w[1, 0, :, 1].sum((-1, -2)), np.array([0.75, 0.25]) ** 4
        )
        self.assertFalse(w[..., 2:, :, :].any())

    def test_bad_prior(self):
        with self.assertRaises(ValueError):
            rule.support(np.array([0.75]), np.array([0.8]))

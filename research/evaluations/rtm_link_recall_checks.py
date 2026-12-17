"""Exact enumerations for point-of-use trust decisions."""

import unittest

import numpy as np
import rtm_link_ceiling as cap
import rtm_link_recall as task


class RecallTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1176)
        self.u, self.v = rng.random((2, 16))
        self.log = rng.standard_normal(16) * 3
        self.bit = rng.integers(0, 2, 16)
        self.table = 1 + 5 * rng.random((2, 12))
        self.code = {"x": (self.bit, self.table)}

    def test_full_product(self):
        obs = self.log[None]
        p, _, out = task.options(obs, self.u, self.v, 0.5, self.code)
        weights = []
        preds = []
        for ids in [np.arange(16), *task.swap.INDEX]:
            z = self.log[ids]
            weights.append(self.table[self.bit, task.swap.encode(z)].prod())
            preds.append(self.u + (self.v - self.u) / (1 + np.exp(-z)))
        weights = np.array(weights)
        weights[0] *= 120
        preds = np.array(preds)
        hit, value, mean, miss = out["x"]
        np.testing.assert_allclose(
            mean[0], np.average(preds, axis=0, weights=weights), atol=1e-14, rtol=0
        )
        for i in range(16):
            w = weights.copy()
            w[1:] *= 1 - task.swap.MASK[:, i]
            np.testing.assert_allclose(
                miss[0, i], np.average(preds, axis=0, weights=w), atol=1e-14, rtol=0
            )
        loss = ((preds[1:] - p) ** 2).sum(1)
        np.testing.assert_array_equal(
            task.audit.ties(weights[1:] @ task.swap.MASK), hit[0]
        )
        np.testing.assert_array_equal(
            task.audit.ties((loss * weights[1:]) @ task.swap.MASK), value[0]
        )

    def test_random_audit_moments(self):
        pred, _, p = task.block(self.log, self.u, self.v, 0.5, self.code, None)
        np.testing.assert_array_equal(pred["x_value"][:, 0], task.moments(p))
        np.testing.assert_array_equal(pred["x_hit"][:, 0], task.moments(p))
        q = pred["keep"][0, 1:]
        np.testing.assert_allclose(
            pred["uniform"][:, 1:], (task.moments(p)[:, None] + 7 * task.moments(q)) / 8
        )
        self.assertTrue((pred["uniform"][1] - pred["uniform"][0] ** 2 > 1e-6).any())

    def test_zero_value_and_duplicate(self):
        pred, sel, p = task.block(self.log, self.u, self.u, 0.5, self.code, None)
        np.testing.assert_array_equal(sel["x_value"], np.full((121, 16), 1 / 16))
        for a in pred.values():
            np.testing.assert_allclose(a[0], np.broadcast_to(p, (121, 16)))
        with self.assertRaises(AssertionError):
            task.block(np.zeros(16), self.u, self.v, 0.5, self.code, None)

    def test_oracles(self):
        gain, hard, free = cap.bounds(
            np.array([[1.0, 1.0], [0.0, 0.0], [1.0, 0.0]]), np.array([0.0, 1.0])
        )
        np.testing.assert_array_equal(gain, [0.0, 0.5])
        np.testing.assert_array_equal(hard, [0.0, 0.5])
        np.testing.assert_array_equal(free, [0.5, 0.5])

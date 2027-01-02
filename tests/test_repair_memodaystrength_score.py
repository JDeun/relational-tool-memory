import itertools
import unittest

import numpy as np
from rtm_repair_memodaystrength_policy import choose
from rtm_repair_memodaystrength_score import extrema, summarize


class Strength(unittest.TestCase):
    def test_all_quotas(self):
        rng = np.random.default_rng(57)
        cost = rng.integers(5, size=(5, 3))
        truth = {}
        for p in itertools.product(range(3), repeat=5):
            key = tuple(np.bincount(p, minlength=3))
            truth.setdefault(key, []).append(cost[np.arange(5), p].sum())
        for q, arr in truth.items():
            self.assertEqual(extrema(cost, np.array(q)), (min(arr), max(arr)))
        with self.assertRaises(ValueError):
            extrema(cost, np.array([1, 2, 1]))

    def test_control_and_cluster(self):
        target = np.zeros((64, 4), dtype=int)
        truth = {
            "truth": np.stack([target, np.tile([0, 1, 1, 0], (64, 1))], axis=-1),
            "target": target,
            "source": np.arange(64) % 2,
        }
        g = np.arange(64) % 3
        ep = {"choice": np.zeros(64, dtype=int), "group": g}
        obs = {
            "histories": np.tile([0, 1, 0], (64, 2, 1)),
            "changed": g == 1,
            "calls": g == 0,
        }
        policy = choose(obs, g)
        pred = np.ones((2, 7, 64, 4), dtype=int)
        for i, act in enumerate(policy["action"]):
            pred[:, 3 + act, i] = 0
        iv = np.zeros((2, 4, 64, 4), dtype=int)
        iv[:, 0, 1::2] = 1
        iv[:, 1, ::2] = 1
        result = summarize(ep, {"pred": pred, "intervention": iv}, truth, policy)
        np.testing.assert_array_equal(result["hits"][:, 0], 256)
        np.testing.assert_array_equal(result["conflict"][:, 0], 128)
        np.testing.assert_array_equal(result["maximum"], 256)
        np.testing.assert_array_equal(result["minimum"], 0)
        np.testing.assert_array_equal(
            result["flip"], np.array([[[128, 0], [0, 128]]] * 2)
        )
        self.assertTrue(result["passed"].all())
        pred[:] = 0
        r = summarize(ep, {"pred": pred, "intervention": iv}, truth, policy)
        np.testing.assert_array_equal(r["ci"], 0)
        self.assertFalse(r["passed"].any())

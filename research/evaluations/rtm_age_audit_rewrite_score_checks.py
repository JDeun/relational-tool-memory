"""Compare the common-fault minimizer against full enumeration."""

import unittest
from itertools import product

import numpy as np
import rtm_age_audit_rewrite_score as r


class RewriteTests(unittest.TestCase):
    def test_enumeration(self):
        data = np.random.default_rng(154201).uniform(-1, 1, size=(3, 4, 5, 2))
        res = r.paired(data)

        def evaluate(ids):
            flags = np.arange(4)[None, :] == np.asarray(ids)[:, None]
            return np.where(flags[:, :, None], data[..., 1], data[..., 0]).mean()

        self.assertAlmostEqual(res["normal"], evaluate([-1] * 3))
        self.assertAlmostEqual(
            res["worst"], min(evaluate(ids) for ids in product(range(-1, 4), repeat=3))
        )
        self.assertAlmostEqual(res["worst"], evaluate(res["index"]))
        self.assertAlmostEqual(
            res["random"],
            np.mean([evaluate(ids) for ids in product(range(4), repeat=3)]),
        )

    def test_abstain(self):
        data = np.zeros((4, 16, 64, 2))
        data[..., 1] = 0.25
        result = r.paired(data)
        self.assertEqual(result["index"], [-1] * 4)
        self.assertEqual(result["worst"], 0)
        self.assertEqual(result["random"], 0.25 / 16)
        self.assertFalse(result["pass"])

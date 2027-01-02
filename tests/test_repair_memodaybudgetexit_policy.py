import unittest

import numpy as np
from rtm_repair_memodaybudgetexit_policy import policy


class Routing(unittest.TestCase):
    def setUp(self):
        self.ep = {
            "choice": np.arange(64) % 2,
            "weight": np.tile([0.6, 0.7, 0.8, 0.9], 16),
            "order": np.tile(np.arange(5), (8, 1)),
        }
        p = np.where(self.ep["choice"], self.ep["weight"], 1 - self.ep["weight"])
        shape = (5, 64, 4)
        mid = np.zeros(shape)
        mid[2:4] = np.array([0.75, -0.75, 0.74, -0.3])
        early = (np.abs(mid) >= 0.75) & (self.ep["weight"][None, :, None] >= 0.7)
        tokens = np.ones(shape, dtype=int)
        tokens[4] *= 2
        score = np.where(early, mid, -1.0)
        self.raw = {
            "order": self.ep["order"].copy(),
            "probability": np.broadcast_to(p[None, :, None], shape).copy(),
            "stateBytes": np.broadcast_to(
                np.array([0, 48, 0, 48, 48])[:, None, None], shape
            ).copy(),
            "tokens": tokens,
            "early": early.astype(int),
            "score": score,
            "mid": mid,
            "pred": (score > 0).astype(int),
        }
        self.prior = np.zeros((2, 64, 4), dtype=int)

    def test_valid(self):
        pred, matched = policy(self.ep, self.raw, self.prior, 3)
        np.testing.assert_array_equal(matched, [256, 256])
        self.assertEqual(pred.sum(), 96)

    def test_tampering(self):
        for k in (
            "stateBytes",
            "tokens",
            "early",
            "score",
            "probability",
            "mid",
            "pred",
        ):
            with self.subTest(k=k), self.assertRaises((ValueError, AssertionError)):
                r = self.raw | {k: self.raw[k].copy()}
                r[k][3, 1, 0] += 1
                policy(self.ep, r, self.prior, 3)
        self.prior[1, 0, 0] = 1
        with self.assertRaises(ValueError):
            policy(self.ep, self.raw, self.prior, 3)

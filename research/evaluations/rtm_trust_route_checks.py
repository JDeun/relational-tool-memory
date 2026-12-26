"""Check equal-history feasibility and optimal path costs on miniature examples."""

import unittest
from copy import deepcopy

import numpy as np
import rtm_trust_route_score as score


class RouteChecks(unittest.TestCase):
    def test_prefix(self):
        left = {
            "steps": list(range(7)),
            "replies": [0] * 7,
            "stop": 2,
            "answer": 0,
            "joint": np.zeros((64, 4, 2)),
        }
        right = deepcopy(left)
        right["stop"] = 4
        self.assertEqual(score.route.test_pair(left, right), (False, 2))
        right["replies"][3] = 1
        self.assertEqual(score.route.test_pair(left, right), (False, 2))
        right["replies"][2] = 1
        self.assertEqual(score.route.test_pair(left, right), (True, 2))
        right["joint"][1] = 1
        with self.assertRaises(AssertionError):
            score.route.test_pair(left, right)

    def test_best(self):
        c = np.tile([[[0.0, 1.0], [1.0, 0.0]]], (2, 1, 1))
        mask = np.tile(np.eye(2, dtype=bool), (2, 1, 1))
        mask[1, 0, 1] = True
        r = score.best(c, mask, 0.5)
        self.assertEqual(
            r["loss"], {"free": 0.0, "causal": 0.25, "same": 0.5, "fixed": 0.5}
        )
        self.assertEqual(r["choices"], [[0, 0], [0, 1]])
        self.assertEqual(r["splitMatters"], 1)
        self.assertEqual(r["causalityMatters"], 1)

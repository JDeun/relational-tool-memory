"""R1374-75. Shared record components and conservative unit checks."""

import unittest

import numpy as np
import rtm_trust_share_score as score


class ShareChecks(unittest.TestCase):
    def test_chains(self):
        rows = [["a", "b"], ["b", "c"], ["c", "d"], ["e", "f"]]
        info = score.study.components(rows)
        self.assertEqual(info["largest"], 3)
        self.assertEqual(info["shared"], 2)
        self.assertEqual(info["unique"], 6)
        self.assertEqual(info["affected"], 3)
        self.assertEqual(info["components"], [[0, 1, 2], [3]])

    def test_cross_boundary(self):
        groups = np.arange(128).reshape(64, 2)
        score.design(groups)
        groups[[0, 10], 1] = groups[[10, 0], 1]
        with self.assertRaises(AssertionError):
            score.design(groups)

    def test_signs(self):
        groups = score.design(np.arange(128).reshape(64, 2))
        equal = np.full((32, 64), 1 / 64)
        values = np.broadcast_to(np.arange(1, 5)[:, None, None], (4, 32, 64))
        doc = score.audit(values, groups, equal)
        self.assertEqual(doc["atLeast"], 1)
        self.assertEqual(doc["assignments"], 16)
        self.assertEqual(doc["paired"], [2.5, 2.5])
        self.assertEqual(doc["leaveOneOut"], [3.0, 8 / 3, 7 / 3, 2.0])
        self.assertGreaterEqual(doc["family"][0], 1.0)
        self.assertLessEqual(doc["stratified"][1], 4.0)
        self.assertEqual(score.audit(0 * values, groups, equal)["atLeast"], 16)

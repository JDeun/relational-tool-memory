"""Synthetic selective-rerun contracts, independent of Dory outputs."""

import unittest

import numpy as np

try:
    from rtm_repair_memodaydory_adaptive import draws
    from rtm_repair_memodaydory_adaptivescore import evaluate
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    draws = None


@unittest.skipIf(draws is None, "requires torch")
class Adaptive(unittest.TestCase):
    def setUp(self):
        _, layout, order = draws()
        np.testing.assert_array_equal(np.sort(layout.ravel()), np.arange(32))
        for row in layout:
            np.testing.assert_array_equal(np.sort(row // 4), np.arange(8))
        v = np.ones((2, 4, 4), np.int64)
        scores = np.ones((2, 4, 4, 8))
        scores[0, :, :, 0] = -0.1
        self.data = {
            "layout": layout,
            "order": order,
            "ns": np.stack([v[0] * 5, v[0] * 10]),
            "extra": v[0] * 4,
            "pick": v[0] * 0,
            "repeat": v[0],
            "baseline": v * 90,
            "peak": v * 100,
            "joint": v[0] * 101,
            "scores": scores,
        }
        self.expected = np.ones((4, 8))

    def test_gate(self):
        out = evaluate(self.data, self.expected)
        np.testing.assert_array_equal(out["rescued"], [4] * 4)
        self.assertTrue(out["kept"].all())
        self.assertFalse(out["internal"])
        self.data["extra"][0, 1] += 1
        self.data["joint"][1, 2] += 1
        np.testing.assert_array_equal(
            evaluate(self.data, self.expected)["kept"], [False, False, True, True]
        )

    def test_selection(self):
        self.data["pick"][0, 2] = 2
        with self.assertRaises(AssertionError):
            evaluate(self.data, self.expected)

    def test_replication(self):
        self.data["repeat"][0, 1] = -1
        with self.assertRaises(AssertionError):
            evaluate(self.data, self.expected)

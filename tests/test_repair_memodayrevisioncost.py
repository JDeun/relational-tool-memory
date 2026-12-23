"""Cost per correct request and validity of partial recomputation."""

import unittest

import numpy as np
import rtm_repair_memodayrevisioncost_measure as m
from rtm_repair_memodayrevisioncost_score import grade
from rtm_repair_memodayrevisioncost_verify import check


class TestCost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = m.d.read(9192)
        cls.policy = m.d.read(9196)

    def setUp(self):
        slots, pairs, order = m.schedule(self.bank)
        scores = np.stack(
            [
                self.policy["scores"][[0, 0, 1, 2], a, 0][:, slots, pairs].T
                for a in (0, 0, 5, 3)
            ],
            axis=1,
        )
        cost = np.full((16, 4, 4, 3), 1000000, np.int64)
        cost[:, :, 1, 0] = 0
        cost[:, 0, 3, 0] *= 10
        size = np.zeros((16, 4, 3), np.int64)
        size[:, :, 0] = 900
        size[:, :, 2] = 100
        size[:, 1, 1] = 150
        self.raw = {
            "slots": slots,
            "pairs": pairs,
            "order": order,
            "scores": scores,
            "wall": cost,
            "cpu": 2 * cost,
            "bytes": size,
            "tokens": np.ones((16, 4, 2), np.int64),
        }

    def evaluate(self):
        result = grade(self.raw, self.policy)
        check(self.bank, self.policy, self.raw, result)
        return result

    def test_revision_and_storage(self):
        out = self.evaluate()
        self.assertTrue(out["stable"])
        self.assertTrue(out["improved"])
        self.assertAlmostEqual(out["saving"], 0.75)
        self.assertAlmostEqual(out["memory"], 1.15)
        np.testing.assert_allclose(out["cpu"], out["total"] * 2)
        self.raw["bytes"][:, 1, 1] += 1
        self.assertFalse(self.evaluate()["improved"])

    def test_wrong_replay_is_never_accepted(self):
        self.raw["scores"][0, 1, 2] += 1
        out = self.evaluate()
        for key in ("stable", "improved", "efficient"):
            self.assertFalse(out[key])

    def test_read_fork_required(self):
        self.raw["wall"][0, 3, 1, 1] = 0
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_no_timing_gain(self):
        self.raw["wall"][:, 0] = self.raw["wall"][:, 1]
        self.assertFalse(self.evaluate()["improved"])

    def test_equal_inputs(self):
        self.raw["tokens"][1, 3, 0] += 1
        with self.assertRaises(AssertionError):
            self.evaluate()

    def test_repeated_policy_not_allowed(self):
        self.raw["slots"][0] = self.raw["slots"][1]
        with self.assertRaises(AssertionError):
            self.evaluate()

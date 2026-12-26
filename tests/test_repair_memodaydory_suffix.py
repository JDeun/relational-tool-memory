"""Toy-only tests for dropping one continuation before the answer."""

import unittest

import numpy as np
from rtm_repair_memodaydory_suffix import choose, cost, decode, summarize
from rtm_repair_memodaydory_suffix_check import verify


class Suffix(unittest.TestCase):
    def setUp(self):
        self.z = np.array([-0.25, 0.3, 0.23, -1.0])
        self.probe = np.array([[2, 1], [0, 1], [3, 1], [-1, 1]], np.float32)
        self.full = np.tile(
            np.array([[1, -1], [1, 0], [1, -1], [0, 0]], np.float32), (2, 1, 1)
        )
        self.yes = self.full[0] > 0
        self.chosen = choose(self.z, self.probe)

    def test_polarity_and_ties(self):
        expected = np.array([[0, 1], [1, 0], [0, 0], [1, 1]], np.int8)
        np.testing.assert_equal(self.chosen[:, :2], expected)
        self.assertTrue((self.chosen[:, 2:] == -1).all())
        pred = decode(self.z, self.chosen, self.full)
        self.assertTrue(
            verify(self.z, self.probe, self.full, self.chosen, pred, self.yes)
        )
        np.testing.assert_equal(pred[0, 0], [[1, 1], [1, 0], [1, 0], [0, 0]])
        self.full[:, 0, 1] *= -1
        np.testing.assert_equal(
            pred[:, 0], decode(self.z, self.chosen, self.full)[:, 0]
        )

    def test_relabel_endpoints(self):
        pred = decode(self.z, self.chosen, self.full)
        swapped = choose(self.z, self.probe[:, ::-1])
        moved = decode(self.z, swapped, self.full[:, :, ::-1])
        np.testing.assert_equal(moved[:, :, :, ::-1], pred[:, [0, 1, 3, 2]])

    def test_budget(self):
        widths = np.arange(1, 9).reshape(1, 8)
        np.testing.assert_equal(cost(self.chosen, widths), [[8, 6, 3328, 3184]])
        np.testing.assert_equal(
            cost(np.zeros_like(self.chosen), widths), [[8, 4, 3328, 3040]]
        )
        np.testing.assert_equal(
            cost(np.full_like(self.chosen, -1), widths), [[8, 8, 3328, 3328]]
        )
        self.chosen[2, 0] = -1
        with self.assertRaises(ValueError):
            cost(self.chosen, widths)

    def test_scenario_reversal(self):
        yes = np.ones((96, 2), bool)
        z = np.full(96, -1.0)
        probe = np.tile(np.array([[4, 1]], np.float32), (96, 1))
        full = np.ones((2, 96, 2), np.float32)
        full[:, 0, 1] = -1
        full[:, 5, 0] = -1
        ref = np.zeros((96, 6), np.int64)
        ref[:, 3] = np.arange(96) // 4
        selection = choose(z, probe)
        budget = cost(selection, np.full((24, 8), 50))
        pred = decode(z, selection, full)
        result = summarize(yes, z, full, pred, selection, ref, budget)
        self.assertEqual(result["checks"][0]["gain"], [0, 0])
        self.assertEqual(result["checks"][0]["minimumWithoutOne"], [-1, -1])
        self.assertFalse(result["noninferiorCounts"])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            choose(self.z, self.probe.astype(float))
        self.z[0] = np.nan
        with self.assertRaises(ValueError):
            choose(self.z, self.probe)

"""Synthetic checks of endpoint alignment and the amplified timing comparison."""

import unittest

import numpy as np
from rtm_repair_memodayboost_check import schedule, verify
from rtm_repair_memodayboost_cost import expand
from rtm_repair_memodayfocuspair_data import edges
from rtm_repair_memodaywriter_cost import compare, targets


class BoostCost(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(92)
        self.index = edges(19)
        self.truth = rng.choice([-1, 1], (2, 32))
        self.tick, self.order = schedule(
            np.ones(32), np.tile([0.50001, 0.5, 0.49999, 0.5], (2, 8))
        )
        self.boost = rng.normal(size=(8, 3, 16, 16))
        selected = np.stack(
            [self.boost[:, t // 4, j % 16] for j, t in enumerate(self.tick)]
        )
        lengths = np.full((16, 2), 64, np.int64)
        ns = np.full((32, 8, 3), 1_000_000, np.int64)
        ns[:, 3:, 0] *= 10
        self.raw = {
            "scores": selected.astype(np.float32),
            "tick": self.tick.copy(),
            "order": self.order.copy(),
            "lengths": lengths,
            "timedLengths": np.tile(lengths, (2, 1)),
            "ns": ns,
            "base": np.full((32, 8), 256, np.int64),
        }

    def compare(self):
        return compare(
            self.raw,
            {"tick": self.tick, "order": self.order},
            expand(self.boost, self.tick),
            targets(self.index, self.truth),
            True,
            True,
        )

    def verify(self, result):
        verify(
            self.raw,
            result,
            self.index,
            self.truth,
            self.boost,
            self.tick,
            self.order,
            True,
            True,
        )

    def test_ticks_before_rounding_and_twin_boundary(self):
        prior = np.tile([1, -1, 1, -1], 8)
        prob = np.tile([0.49999, 0.49999, 0.5, 0.5], (2, 8))
        prob[1] = 1 - prob[1]
        tick, order = schedule(prior, prob)
        np.testing.assert_array_equal(tick[:16], np.tile([8, 0, 4, 4], 4))
        np.testing.assert_array_equal(tick[16:], np.tile([0, 8, 4, 4], 4))
        np.testing.assert_array_equal(
            np.sort(order, axis=1), np.tile(np.arange(8), (32, 1))
        )
        prob[1, 16] = np.nan
        with self.assertRaises(ValueError):
            schedule(prior, prob)

    def test_neutral_and_amplified_paths(self):
        result = self.compare()
        self.verify(result)
        self.assertTrue(result["valid"] and result["efficient"])
        self.assertEqual(result["wins"].shape, (5,))
        result["hits"][7] -= 1
        with self.assertRaises(AssertionError):
            self.verify(result)

    def test_alignment_and_interval_errors(self):
        for key in ("tick", "order", "timedLengths", "scores"):
            with self.subTest(key=key):
                value = self.raw[key].flat[0]
                self.raw[key].flat[0] += 1
                result = self.compare()
                self.verify(result)
                self.assertFalse(result["valid"] or result["efficient"])
                self.raw[key].flat[0] = value

    def test_reject_interior_tick_and_missing_arm(self):
        with self.assertRaises(ValueError):
            expand(self.boost[:7], self.tick)
        self.tick[0] = 1
        with self.assertRaises(ValueError):
            expand(self.boost, self.tick)
        with self.assertRaises(ValueError):
            self.verify({})

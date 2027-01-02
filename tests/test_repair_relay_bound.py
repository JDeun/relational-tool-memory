"""Label-free synthetic checks for the relay contrasts and decision screen."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_relay_bound as probe
import rtm_repair_relay_decision as decision


def displays(margin, bias=8.0):
    """The displayed A logit wins both placements if the position bias dominates."""
    x = np.empty((48, margin.shape[1], 2))
    x[::2, :, 0] = bias + margin + 3
    x[::2, :, 1] = 3
    x[1::2, :, 0] = bias - margin - 4
    x[1::2, :, 1] = -4
    return x


class RelayBoundTest(unittest.TestCase):
    def test_signed_arms_and_placement_bias(self):
        x = np.tile([1, 4, -2, 3, 0, 4, -5, 0, -2], (24, 1))
        fixed = np.tile([-1, -4, 1, 0], (24, 1))
        slope = np.tile([[10.0, 8.0], [8.0, 2.0]], (24, 1))
        v = probe.measure(displays(x), displays(fixed), slope)
        np.testing.assert_array_equal(v["margin"], x)
        np.testing.assert_array_equal(v["gradient"], np.tile([1, 3], (24, 1)))
        expected = np.array([[5, 6, -1], [-1, 3, -4], [3, 0, 1], [-3, -3, 0]])
        np.testing.assert_array_equal(v["control"], np.tile(expected, (24, 1, 1)))
        # With a strong placement bias all 48 raw decisions choose A.
        self.assertTrue((displays(x)[..., 0] > displays(x)[..., 1]).all())
        np.testing.assert_array_equal(
            v["disagreement"][0], [[0, 0, 1], [0, 1, 0], [0.5, 0, 0.5], [0, 0, 0.5]]
        )
        np.testing.assert_allclose(v["bound"], 0.4275 * np.array([0.5, 1, 2]) / 4)
        self.assertEqual(v["median"], 1.5)
        np.testing.assert_array_equal(v["medianByAction"], [5, 1, 1, 2])

    def test_literal_rows_only_change_the_all_question_median(self):
        margins = np.ones((24, 9))
        fixed = np.ones((24, 4))
        margins[1::2, 5:] = -1
        v = probe.measure(displays(margins), displays(fixed), np.zeros((48, 2)))
        np.testing.assert_array_equal(v["bound"], 0)
        np.testing.assert_array_equal(v["disagreement"][1::2], 1)
        self.assertEqual(v["median"], 1)
        margins[0, 5] = 0
        w = probe.measure(displays(margins), displays(fixed), np.zeros((48, 2)))
        np.testing.assert_allclose(w["bound"], 0.4275 / 96)
        np.testing.assert_allclose(w["boundByAction"][0], 0.4275 / 24)
        np.testing.assert_array_equal(w["boundByAction"][1:], 0)

    def test_label_free_upper_bound_for_arbitrary_binary_utilities(self):
        rng = np.random.default_rng(230)
        x = rng.integers(-2, 3, size=(24, 9))
        fixed = rng.integers(-2, 3, size=(24, 4))
        v = probe.measure(displays(x), displays(fixed), rng.normal(size=(48, 2)))

        # Maximize each cell independently over the two extreme payoff tables.
        # Actual outcomes need not attain all cellwise maxima together.
        def payout(margin, utilities):
            a, b = utilities
            return np.where(margin > 0, a, np.where(margin < 0, b, (a + b) / 2))

        gains = []
        for u in ((0.4, 0.8275), (0.8275, 0.4)):
            joint = payout(x[::2, 5:, None], u)
            gains.append(joint - payout(v["control"][::2], u))
        np.testing.assert_allclose(v["bound"], np.maximum(*gains).mean((0, 1)))

    def test_data_contract_and_pinned_order(self):
        packet = {
            "logits": np.zeros((48, 9, 2)),
            "fixed": np.ones((48, 4, 2)),
            "slope": np.zeros((48, 2)),
        }
        manifest = {
            "order": np.tile([0, 1], 24),
            "role": np.tile([0, 0, 1, 1], 12),
        }
        pins = {n: str(n) for n in range(6754, 6759)}
        with (
            patch.object(probe, "PINS", pins),
            patch.object(
                probe.io, "load", side_effect=[{}, manifest, packet, packet]
            ) as load,
        ):
            meta, arrays = probe.report()
            self.assertEqual(meta["run"], 6758)
            self.assertEqual(
                load.call_args_list[0].args, (probe.src.file(6757, "verify"), "6757")
            )
        self.assertEqual(arrays["margin"].shape, (2, 24, 9))
        self.assertEqual(arrays["bound"].shape, (2, 3))
        self.assertEqual(arrays["control"].shape, (2, 24, 4, 3))
        with self.assertRaises(ValueError):
            probe.measure(**{**packet, "fixed": packet["fixed"][:-1]})
        packet["slope"][-1, 0] = np.inf
        with self.assertRaises(ValueError):
            probe.measure(**packet)


class RelayDecisionTest(unittest.TestCase):
    def setUp(self):
        self.valid = np.ones(2, dtype=bool)
        self.direction = np.array([36, 48])
        self.median = np.array([0.001, 0.1])
        self.bound = np.full((2, 3), 0.01)

    def decide(self):
        return decision.decide(self.valid, self.direction, self.median, self.bound)

    def test_boundaries_and_independent_controls(self):
        v = self.decide()
        self.assertTrue(v["screen"])
        np.testing.assert_array_equal(v["predictions"], [True, True, False])
        for i in range(3):
            self.bound[1, i] = 0.0099
            v = self.decide()
            self.assertTrue(v["pathPass"].all())
            self.assertFalse(v["screen"])
            self.assertEqual(v["boundPass"].sum(), 5)
            np.testing.assert_array_equal(v["modelPass"], [True, False])
            self.assertEqual(v["predictions"][2], i == 2)
            self.bound[1, i] = 0.01

    def test_live_direction_and_numeric_checks_are_distinct(self):
        self.valid[1] = False
        self.direction[0] = 35
        self.median[1] = 0.00099
        v = self.decide()
        np.testing.assert_array_equal(
            v["check"], [[True, False, True], [False, True, False]]
        )
        np.testing.assert_array_equal(v["predictions"], False)
        self.assertFalse(v["pathPass"].any())
        self.assertFalse(v["screen"])
        self.direction[1] = 49
        with self.assertRaises(ValueError):
            self.decide()
        self.direction[1] = 44
        self.bound[0, 2] = np.nan
        with self.assertRaises(ValueError):
            self.decide()


if __name__ == "__main__":
    unittest.main()

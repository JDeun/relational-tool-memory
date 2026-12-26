"""R7618 synthetic checks of cause collisions, fixed cost and repaired readings."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memocause_score as score
from test_repair_memocause_policy import example


def plan(collision=False):
    return score.p.policy(*example(collision))


class CauseScoreTest(unittest.TestCase):
    def test_disjoint_causes(self):
        z = plan()
        # A two-call read is correct on the first channel and wrong on the
        # second. A one-call read always ties, independent of discrepancy.
        for t in range(8):
            sign = 1 - 2 * (t % 2)
            z["votes"][:, :, :, t, t, 0] = [sign, -sign]
        y = score.evaluate(z)
        np.testing.assert_allclose(y["accuracy"], [5 / 6, 0.5, 2 / 3, 1, 0.75])
        np.testing.assert_allclose(y["calls"], [1.5, 1, 1.5, 2, 1.5])
        np.testing.assert_allclose(
            y["confusion"][0], [[1, 0, 0], [0.5, 0.5, 0], [0, 0, 1]]
        )
        np.testing.assert_allclose(y["confusion"][3], np.eye(3))
        np.testing.assert_allclose(
            y["confusion"][4], (y["confusion"][1] + np.eye(3)) / 2
        )
        self.assertEqual(y["response"].shape, (2, 5, 2))
        np.testing.assert_allclose(y["response"][0, :, 0], y["calls"] / 2)
        np.testing.assert_allclose(y["response"][1, :, 1], 1 - y["calls"] / 2)
        self.assertEqual(y["bound"].item(), 1.0)
        self.assertEqual(y["coin"].item(), 0.5)
        self.assertTrue(y["passed"])

    def test_coincident_causes_are_pooled(self):
        # For four of eight truths, two of six donor pairs exactly mimic
        # a single corruption. Their weight is 1 while corruption weighs 3.
        z = plan(True)
        y = score.evaluate(z)
        self.assertAlmostEqual(float(y["bound"]), 1 - (4 / 8) * (2 / 18))
        np.testing.assert_allclose(y["accuracy"][3], y["bound"])
        np.testing.assert_allclose(y["confusion"][3, 2], [0, 1 / 6, 5 / 6])
        np.testing.assert_allclose(y["coin"], 17 / 36)
        np.testing.assert_allclose(y["calls"][[0, 4]], 1 + 17 / 36)
        np.testing.assert_allclose(y["confusion"].sum(2), 1)
        np.testing.assert_allclose(
            y["confusion"].trace(axis1=1, axis2=2) / 3, y["accuracy"]
        )
        np.testing.assert_allclose(
            y["confusion"][4], (19 * y["confusion"][1] + 17 * y["confusion"][3]) / 36
        )
        np.testing.assert_array_equal(y["response"], 0.5)

    def test_replaced_slot_on_mismatch_and_on_match(self):
        for source in (0, 1):
            with self.subTest(source=source):
                z = plan(True)
                z["pick"].fill(2 - 2 * source)
                # Only item 0 and rule 0 have these verified indices.
                # A matching donor 3 on the left or 2 on the right shares
                # the label but must still be replaced by the verified slot.
                a, b = (0, 3) if source == 0 else (2, 0)
                z["votes"][0, 0, :, a, b, 1 + source, 0] = 1
                z["votes"][1, 0, :, 0, 0, 3 + source, 1] = 1
                y = score.evaluate(z)
                step = 0.5 / (32 * 2 * 18)
                np.testing.assert_allclose(
                    y["response"][0, :, 0], 0.5 + step * np.array([1, 1, 0, 0, 19 / 36])
                )
                np.testing.assert_allclose(
                    y["response"][1, :, 1],
                    0.5 + 3 * step * np.array([0, 1, 1, 0, 19 / 36]),
                )
                np.testing.assert_array_equal(y["response"][0, :, 1], 0.5)
                np.testing.assert_array_equal(y["response"][1, :, 0], 0.5)

    def test_response_loss_veto_and_lock(self):
        z = plan()
        z["pick"].fill(2)
        for slot in range(8):
            z["votes"][1, :, :, slot, :, 3, 1] = 1 - 2 * (slot % 2)
        y = score.evaluate(z)
        self.assertEqual(y["response"][1, 0, 1], 0.5)
        self.assertEqual(y["response"][1, 4, 1], 0.625)
        self.assertFalse(y["passed"])
        with (
            patch.object(score, "PINS", {7617: "wrong"}),
            self.assertRaises(ValueError),
        ):
            score.report()
        with (
            patch.object(score, "PINS", {7617: score.LOCK}),
            patch.object(score.io, "load", return_value=z),
        ):
            meta, new = score.report()
        self.assertEqual(meta["run"], 7618)
        np.testing.assert_array_equal(new["response"], y["response"])

    def test_no_per_case_randomization(self):
        z = plan()
        z["continue"][0, -1] = 0
        with self.assertRaises(ValueError):
            score.evaluate(z)

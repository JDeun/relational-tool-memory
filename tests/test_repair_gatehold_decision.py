"""Synthetic admission boundaries for R6744."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_gatehold_decision as decision


class GateholdDecisionTest(unittest.TestCase):
    def setUp(self):
        a = self.fresh = np.zeros((2, 2, 5, 7, 4, 2, 4))
        a[:, :, 0, :, :2, :, 0] = 0.49
        a[:, :, 0, 0, :2, :, 0] = 0.47
        a[:, :, 0, 1, :2, :, 0] = 0.50
        a[:, :, 0, 1, :2, :, 1] = 0.01
        a[:, :, 0, 1, 2:, :, 1] = 1  # Not mandatory.
        a[:, :, 1:, 2:6, :, :, 0] = 1  # Other gates cannot replace ridge.
        self.correct = np.zeros((2, 3, 2, 2), dtype=np.uint8)
        self.correct[:, 0] = 7
        self.ordinary = np.full((2, 5), 24, dtype=np.uint8)
        self.ordinary[:, 0] = 0

    def decide(self):
        return decision.decide(self.fresh, self.correct, self.ordinary)

    def test_inclusive_limits_and_scope(self):
        out = self.decide()
        self.assertEqual(out["lead"].shape, (2, 2, 4, 2, 3))
        self.assertEqual(out["pass"].shape, (2, 2, 4, 2, 4))
        np.testing.assert_allclose(out["lead"][0, 1, 1, 1], [0.03, 0.01, 0.01])
        self.assertTrue(out["pass"][:, :, :2].all())
        self.assertFalse(out["pass"][:, :, 2:].any())
        self.assertTrue(out["gateScreen"])
        self.assertTrue(out["screen"])
        self.assertFalse(out["predictions"][2])

    def test_every_direct_and_empty_slot_can_defeat_internal(self):
        for reader in range(2, 7):
            with self.subTest(reader=reader):
                key = (1, 1, 0, reader, 1, 1, 0)
                self.fresh[key] = 0.49001
                out = self.decide()
                self.assertTrue(out["gateScreen"])
                self.assertFalse(out["screen"])
                np.testing.assert_array_equal(out["superiorityPass"], [True, False])
                np.testing.assert_array_equal(out["modelPass"], [True, False])
                self.assertEqual(out["pass"][:, :, :2].sum(), 63)
                self.assertFalse(out["pass"][1, 1, 1, 1, 2 if reader == 6 else 1])
                self.assertEqual(out["predictions"][2], reader == 4)
                self.fresh[key] = 0.49

    def test_one_missed_gate_cell_cannot_be_averaged_away(self):
        self.correct[:, 0] = 8
        for array, key, bad in (
            (self.fresh, (0, 0, 0, 0, 1, 1, 0), 0.471),
            (self.fresh, (0, 1, 0, 1, 0, 0, 1), 0.0101),
            (self.correct, (0, 0, 1, 0), 6),
            (self.correct, (0, 0, 0, 1), 6),
            (self.ordinary, (0, 0), 1),
        ):
            with self.subTest(key=key):
                original = array[key]
                array[key] = bad
                out = self.decide()
                self.assertFalse(out["gateScreen"])
                self.assertFalse(out["screen"])
                np.testing.assert_array_equal(out["gateModelPass"], [False, True])
                self.assertTrue(out["superiorityPass"].all())
                array[key] = original

    def test_direction_of_predictions_and_ties(self):
        self.fresh[:, :, 2, 1, :2, :, 1] = 0.03
        self.fresh[0, :, 1, 1, :2, :, 1] = 0.02
        self.fresh[1, :, 0, 4, :2, :, 0] = 0.501
        self.correct[0, 1] = 8
        out = self.decide()
        np.testing.assert_array_equal(out["predictions"], [True, True, True])
        np.testing.assert_allclose(out["rawReduction"], [0.02, 0.02])
        np.testing.assert_allclose(out["lexicalReduction"], [0.01, -0.01])
        np.testing.assert_allclose(out["lexicalAccuracy"], [-1 / 8, 7 / 8])
        np.testing.assert_allclose(out["tangentLead"][1], -0.001)
        self.fresh[1, :, 1:3, 1, :2, :, 1] = 0.01
        np.testing.assert_array_equal(
            self.decide()["predictions"], [False, False, True]
        )

    def test_invalid_inputs(self):
        for args in (
            (self.fresh[..., :3], self.correct, self.ordinary),
            (self.fresh, self.correct[:, :2], self.ordinary),
            (self.fresh, self.correct, self.ordinary[:, :4]),
            (self.fresh, self.correct / 2, self.ordinary),
            (self.fresh, self.correct + 2, self.ordinary),
            (self.fresh, self.correct, self.ordinary + 1),
            (self.fresh + np.nan, self.correct, self.ordinary),
            (self.fresh + 0.1, self.correct, self.ordinary),
            (self.fresh - 0.1, self.correct, self.ordinary),
        ):
            with self.assertRaises(ValueError):
                decision.decide(*args)

    def test_requires_pinned_verification_first(self):
        pins = {6742: "score-pin", 6743: "verify-pin"}
        with (
            patch.object(decision, "PINS", pins),
            patch.object(decision.io, "load", side_effect=ValueError) as load,
        ):
            with self.assertRaises(ValueError):
                decision.report()
            load.assert_called_once_with(decision.data.file(6743, "verify"), pins[6743])


if __name__ == "__main__":
    unittest.main()

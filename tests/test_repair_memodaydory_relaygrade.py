"""Synthetic read margins for the finite two-relay scorecard."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_relaygrade import grade


def _toy():
    levels = (
        (-1, 1),
        (-1, 1),
        (0, 1),
        (-1, 1),
        range(3),
        range(3),
        (0, 1, 4),
        range(8),
    )
    rows = np.stack(np.meshgrid(*levels, indexing="ij"), axis=-1).reshape(-1, 8)
    old, other, high, pulse = rows[:, :4].T
    edit = (high == 1) & (pulse != old)
    scores = np.tile(np.column_stack((old, other)), (7, 1, 1)).astype(float)
    scores[1, :, 0] = pulse
    scores[2:, edit, 0] = pulse[edit]
    # Only the one-shot variant damages B when interference is active.
    scores[3, edit & (rows[:, 6] > 0), 1] *= -1
    return {"rows": rows, "scores": scores, "restored": scores[0].copy()}


class RelayGrade(unittest.TestCase):
    def test_exact_risks_and_delay(self):
        result = grade(_toy())
        json.dumps(result, allow_nan=False)
        accuracy = np.array(result["accuracy"])
        by_delay = np.array(result["byDelay"])
        numerators = np.array(result["counts"])
        np.testing.assert_array_equal(numerators / result["denominator"], accuracy)
        self.assertTrue(result["primary"])
        self.assertTrue(result["restored"])
        self.assertEqual(result["closedFlips"], 0)
        for link, error in enumerate((1 / 16, 7 / 32, 3 / 8)):
            # Always trusting the pulse averages over both historical classes.
            np.testing.assert_array_equal(accuracy[link, 0], [0.75, 1, 0.75])
            np.testing.assert_array_equal(accuracy[link, 1], [25 / 32, 1, 25 / 32])
            rate = 0.5 * (1 - error) + 0.5 * 0.75
            np.testing.assert_array_equal(accuracy[link, 4], [rate, 1, rate])
            # A damaged neighbor costs a joint hit iff the pulse was correct
            # and the state had changed. Two of the three delays cause harm.
            cost = 0.5 * 0.25 * (1 - error)
            self.assertEqual(by_delay[0, link, 3, 2], rate)
            self.assertEqual(by_delay[1, link, 3, 2], rate - cost)
            self.assertEqual(by_delay[2, link, 3, 2], rate - cost)
            self.assertAlmostEqual(accuracy[link, 3, 2], rate - 2 * cost / 3)
            self.assertEqual(result["maxNeighborEffect"][link][3], 2)
            self.assertEqual(result["maxNeighborEffect"][link][4], 0)
            self.assertEqual(result["meanTargetEffect"][link][4], 2)
            self.assertIsNone(result["meanTargetEffect"][link][5])
        for row in result["direct"].values():
            self.assertEqual(row["beatsBoth"], [False] * 3)

    def test_weight_effects_only_when_writing(self):
        raw = _toy()
        old, _, high, pulse = raw["rows"][:, :4].T
        use = (high == 0) & (pulse != old)
        raw["scores"][1, use, 0] *= 2
        actual = np.array(grade(raw)["meanTargetEffect"])[:, 1].astype(float)
        # High and low groups disagree with the old state at different rates.
        high_rate = 0.25 + 0.5 * np.array([1 / 16, 7 / 32, 3 / 8])
        low_rate = high_rate[::-1]
        np.testing.assert_allclose(actual, 2 + low_rate / (high_rate + low_rate))

    def test_strict_improvement_and_closed_form_signs(self):
        raw = _toy()
        raw["scores"][3] = raw["scores"][4]
        self.assertFalse(grade(raw)["primary"])
        raw = _toy()
        i = np.flatnonzero(
            (raw["rows"][:, 2] == 1)
            & (raw["rows"][:, 6] == 1)
            & (raw["rows"][:, 0] != raw["rows"][:, 3])
        )[0]
        raw["scores"][[1, 3, 4], i, 0] = 0
        raw["scores"][6, i, 0] = 1e-12
        report = grade(raw)
        self.assertEqual(report["closedFlips"], 1)
        self.assertTrue(report["gates"]["closedWithinTolerance"])
        self.assertFalse(report["primary"])
        raw = _toy()
        raw["scores"][[1, 4, 6], i, 1] += 1e-6
        self.assertFalse(grade(raw)["gates"]["neighborHeld"])

    def test_reject_malformed_capture(self):
        for key in ("rows", "restored", "scores", "direct"):
            raw = _toy()
            if key == "rows":
                raw[key][0] = raw[key][1]
            elif key == "restored":
                raw[key][0, 1] += 1e-13
            elif key == "scores":
                raw[key][1, 1, 0] = np.nan
            else:
                raw["scores"][5, 1, 1] *= -1
            with self.assertRaises(ValueError):
                grade(raw)

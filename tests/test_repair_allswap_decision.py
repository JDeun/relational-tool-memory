"""Synthetic finite-population tests for the paired path diagnostic."""

import unittest
from unittest.mock import call, patch

import numpy as np
import rtm_repair_allswap_decision as decision

OFF_DIAGONAL = ~np.eye(8, dtype=bool)


def table(held=False):
    a = np.zeros((2, 2, 5 if held else 4, 7, 4, 2, 2, 8, 8, 4))
    a[..., 0] = 0.6
    a[..., 1] = 0.6
    return a


def effects(rows, gain, flip):
    rows[..., 2] = gain * OFF_DIAGONAL
    rows[..., 1] = rows[..., 0] - rows[..., 2]
    rows[..., 3] = flip * OFF_DIAGONAL


class AllSwapDecisionTest(unittest.TestCase):
    def test_all_perfect_matchings_once(self):
        donor = decision.pairings()
        self.assertEqual(donor.shape, (105, 8))
        self.assertEqual(len(set(map(tuple, donor))), 105)
        expected = np.broadcast_to(np.arange(8), donor.shape)
        self.assertFalse((donor == expected).any())
        np.testing.assert_array_equal(np.take_along_axis(donor, donor, 1), expected)
        for i in range(8):
            np.testing.assert_array_equal(
                np.bincount(donor[:, i], minlength=8), 15 * OFF_DIAGONAL[i]
            )

    def test_stratum_extremes_include_both_directions(self):
        a = table()
        # Different winning pairings in each stratum and for each metric.
        # Directed differences are asymmetric, their two-way means are known.
        r, d = np.ogrid[:8, :8]
        for group, parity in np.ndindex(2, 2):
            k = 1 + 2 * group + parity
            gain = 0.07 * ((r ^ d) != k) + (r - d) / 100
            flip = 0.14 * ((r ^ d) == 8 - k)
            effects(a[1, 0, 0, 1, :2, group, parity], gain, flip)
        result = decision.decide(a)
        cell = (1, 0, 0, 1)
        np.testing.assert_allclose(result["mean"][cell], [0.6, 0.54, 0.06, 0.02])
        np.testing.assert_allclose(result["worst"][cell], [0, 0.14], atol=1e-14)
        np.testing.assert_allclose(result["best"][cell], [0.07, 0], atol=1e-14)
        np.testing.assert_array_equal(result["check"][1, 0], [False, False])
        for group, parity in np.ndindex(2, 2):
            i, j = result["worstIndex"][cell][group, parity]
            k = 1 + 2 * group + parity
            np.testing.assert_array_equal(result["donor"][i], np.arange(8) ^ k)
            np.testing.assert_array_equal(result["donor"][j], np.arange(8) ^ (8 - k))

    def test_pairing_shared_across_conditions_only(self):
        a = table(True)
        paired = np.equal.outer(np.arange(8), np.arange(8) ^ 1)
        block = a[:, :, 0, 1]
        effects(block[:, :, 0], 0.002 * paired, 0.02 * paired)
        effects(block[:, :, 1], 0.002 * ~paired, 0.02 * ~paired)
        effects(block[:, :, 2:], -0.3, 1.0)
        result = decision.decide(a, True)
        self.assertEqual(result["worst"].shape, (2, 2, 5, 7, 2))
        self.assertTrue(result["screen"])
        for key in ("worst", "best"):
            np.testing.assert_allclose(result[key][:, :, 0, 1, 0], 0.001)
            np.testing.assert_allclose(result[key][:, :, 0, 1, 1], 0.01)
        effects(block[0, 1, 0], 0.0019 * paired, 0.0201 * paired)
        changed = decision.decide(a, True)
        np.testing.assert_array_equal(changed["check"][0, 1], [False, False])
        np.testing.assert_array_equal(changed["modelPass"], [False, True])
        self.assertFalse(changed["screen"])

    def test_predictions_use_raw_gate_and_shared_tangent(self):
        for held in (False, True):
            with self.subTest(held=held):
                a = table(held)
                effects(a[:, :, 0, 1], 0.06, 0.03)
                effects(a[:, :, 0, 4], 0.065, 0)
                effects(a[:, :, 2, 1], 0.09, 0.06)
                result = decision.decide(a, held)
                np.testing.assert_allclose(result["gap"], -0.005)
                np.testing.assert_array_equal(result["predictions"], [True] * 3)
                # An overall zero gap hides opposite 1 pp gaps between models.
                effects(a[0, :, 0, 4], 0.07, 0)
                effects(a[1, :, 0, 4], 0.05, 0)
                effects(a[1, :, 2, 1], 0.09, 0.03)
                pred = decision.decide(a, held)["predictions"]
                np.testing.assert_array_equal(pred, [not held, True, False])

    def test_bad_exchanges_and_no_history_controls(self):
        a = table()
        with self.assertRaises(ValueError):
            decision.decide(a, True)
        for key in ((0, 0), (0, 6), (-1, 1)):
            cell = a[:, :, key[0], key[1]]
            effects(cell, 0.02, 0)
            with self.assertRaises(ValueError):
                decision.decide(a)
            effects(cell, 0, 0)
        for i, j, field in ((0, 0, 3), (1, 2, 3), (1, 2, 0), (0, 0, 2)):
            key = (0, 0, 0, 1, 0, 0, 0, i, j, field)
            a[key] += 0.01
            with self.assertRaises(ValueError):
                decision.decide(a)
            a[key] -= 0.01

    def test_pinned_verification_before_each_score(self):
        src = decision.src
        for held, n, label in ((False, 6748, ""), (True, 6751, "held-")):
            with (
                patch.object(src, "PINS", {n: "score", n + 1: "audit"}),
                patch.object(
                    src.io, "load", side_effect=[{}, {"table": table(held)}]
                ) as load,
            ):
                meta, result = decision.report(held)
                self.assertEqual(meta["run"], n + 2)
                self.assertEqual(meta["sources"], ["score", "audit"])
                self.assertFalse(result["screen"])
                self.assertEqual(
                    load.call_args_list,
                    [
                        call(src.file(n + 1, label + "verify"), "audit"),
                        call(src.file(n, label + "score"), "score"),
                    ],
                )


if __name__ == "__main__":
    unittest.main()

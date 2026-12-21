"""Synthetic checks for the R6854 integrated segment verifier."""

import unittest
from fractions import Fraction
from itertools import product
from unittest.mock import call, patch

import numpy as np
import rtm_repair_dualcheck_verify as audit


def exact_forecast(history):
    """Enumerate all resets after each observation, including the last."""
    mass = Fraction(0)
    numerators = [Fraction(0)] * 4
    for resets in product((False, True), repeat=len(history)):
        counts = [0] * 4
        weight = Fraction(1)
        for symbol, reset in zip(history, resets, strict=True):
            weight *= Fraction(2 * counts[symbol] + 1, 2 * sum(counts) + 4)
            counts[symbol] += 1
            weight *= Fraction(1 if reset else 11, 12)
            if reset:
                counts = [0] * 4
        mass += weight
        for k in range(4):
            numerators[k] += weight * Fraction(2 * counts[k] + 1, 2 * sum(counts) + 4)
    return np.array([float(x / mass) for x in numerators])


class DualCheckVerifyTest(unittest.TestCase):
    def test_integrated_partitions_match_exact_enumeration(self):
        for h in ([1], [2, 2, 2, 2], [0, 1, 2, 3, 2, 2, 0], [3, 0, 3, 0, 3, 0]):
            expected = exact_forecast(h)
            a, b, c, d = expected
            rows = [expected]
            for seq in (h, h[-4:]):
                rows.append([(seq.count(i) + 0.5) / (len(seq) + 2) for i in range(4)])
            rows.append(np.outer([a + b, c + d], [a + c, b + d]).ravel())
            with patch.object(audit, "BLOCK", 2):
                actual = audit.distributions(np.tile(h, (3, 1)))
            np.testing.assert_allclose(
                actual, np.tile(rows, (3, 1, 1)), atol=1e-15, rtol=0
            )

    def test_check_risk_conditional_bits_and_ties(self):
        dist = np.full((2, 1, 4, 4), 0.25)
        dist[1, 0, 0] = [0.15, 0.05, 0.35, 0.45]
        dist[0, 0, 1] = [0.2, 0.3, 0.35, 0.15]
        p = np.array([[[0.6, 0.5, 0.95, 0.5 - 5e-13]]])
        checks, other, skip = audit.decisions(dist, p, np.array([1, 0, 1, 0]))
        # For the first ticket the risks are 0.44*0.40 and 0.56*0.20.
        np.testing.assert_array_equal(checks[0, 0, 0, :, 0], [1, 0, 0, 0])
        np.testing.assert_array_equal(checks[0, 0, 4, :, 0], [0, 0, 0, 0])
        np.testing.assert_array_equal(
            other[0, 0, 0, :, 0], [[1, 1], [0, 0], [0, 1], [0, 0]]
        )
        np.testing.assert_array_equal(other[0, 0, 1, 1, 0], [1, 0])
        np.testing.assert_array_equal(other[0, 0, 4, 0, 0], [0, 1])
        np.testing.assert_array_equal(skip[:, 0], [[0, 0], [1, 0]])

    def test_invalid_codes_and_pair_map(self):
        for h in (np.array([4]), np.array([-1]), np.array([0.5]), np.zeros(25, int)):
            with self.assertRaises(ValueError):
                audit.distributions(h)
        dist = np.full((1, 2, 4, 4), 0.25)
        with self.assertRaises(ValueError):
            audit.decisions(dist, np.ones((1, 1, 2)), np.array([0, 1]))
        with self.assertRaises(ValueError):
            audit.decisions(dist, np.array([[[0.1, np.nan]]]), np.array([0, 0]))

    def test_forward_policy_preserves_panel_and_scenario_across_shuffled_tickets(self):
        import rtm_repair_dualcheck_policy as policy

        rng = np.random.default_rng(127)
        h = rng.integers(4, size=(2, 4, 24, 64, 24), dtype=np.uint8)
        p = rng.random((2, 6, 48))
        p[:, 0] = 0.5
        key = rng.permutation(48) // 2
        dist, _ = policy.learn(h)
        result = audit.verify(
            {"history": h, "ticketPair": key},
            {"dist": dist, "probability": p, **policy.choose(dist, p, key)},
        )
        self.assertTrue(result["passed"])
        self.assertLessEqual(result["maxError"], 1e-12)

    def test_report_reads_aligned_policy_and_no_score(self):
        import rtm_repair_dualcheck_data as src

        pins = {6847: "prior", 6851: "past", 6853: "corrected"}
        prior = {"probability": np.zeros((2, 6, 48))}
        with (
            patch.object(src, "PINS", pins),
            patch.object(src.io, "load", side_effect=[{}, prior, prior]) as load,
            patch.object(audit, "verify", return_value={"passed": True}),
        ):
            header, _ = audit.report()
        self.assertEqual(
            load.call_args_list,
            [
                call(src.DEST, "past"),
                call(src.file(6853, "aligned"), "corrected"),
                call(src.prior.file(6847, "policy"), "prior"),
            ],
        )
        self.assertEqual(header["sources"], ["prior", "past", "corrected"])
        self.assertEqual(header["freeze"], "corrected")

    def test_full_panel_rejects_unrealized_conditional_and_distribution_tampering(self):
        history = np.zeros((2, 4, 24, 64, 24), np.uint8)
        data = {"history": history, "ticketPair": np.tile(np.arange(24), 2)}
        shape = (2, 4, 2, 6, 5, 48, 64)
        dist = np.tile(
            audit.distributions(history[0, 0, 0, 0]), (*history.shape[:-1], 1, 1)
        )
        policy = {
            "dist": dist,
            "probability": np.full((2, 6, 48), 0.5),
            "select": np.zeros(shape, np.uint8),
            "other": np.zeros((*shape, 2), np.uint8),
            "skip": np.zeros((*history.shape[:-1], 2), np.uint8),
        }
        result = audit.verify(data, policy)
        self.assertTrue(result["passed"])
        self.assertLessEqual(result["maxError"], 1e-12)
        np.testing.assert_array_equal(result["checked"], [1474560, 2949120, 24576])
        policy["other"].flat[-1] = 1
        with self.assertRaises(AssertionError):
            audit.verify(data, policy)
        policy["other"].flat[-1] = 0
        dist.flat[-1] += 1e-8
        with self.assertRaises(ValueError):
            audit.verify(data, policy)

"""Synthetic checks for 48-graph paired restart gains and preservation limits."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaysignreset_verify as audit


class RestartAuditTest(unittest.TestCase):
    def setUp(self):
        self.delta = np.zeros((4, 6))
        self.delta[0, 1] = self.delta[1, 1] = self.delta[2, 2] = -0.25
        self.delta[2, 1] = 0.75
        self.delta[2, 4] = 0.5
        self.ci = np.repeat(self.delta[..., None], 2, axis=-1)

    def test_preregistered_boundaries(self):
        self.assertEqual(audit._gates(self.delta, self.ci), (True, True))
        for key in ((0, 1), (1, 1), (2, 2), (2, 1)):
            d = self.delta.copy()
            d[key] -= 0.001
            self.assertEqual(audit._gates(d, self.ci), (False, False))
        self.delta[2, 4] -= 0.001
        self.assertEqual(audit._gates(self.delta, self.ci), (True, False))

    def test_strictly_positive_lower_limits(self):
        self.ci[2, 4, 0] = 0
        self.assertEqual(audit._gates(self.delta, self.ci), (True, False))
        self.ci[2, 1, 0] = 0
        self.assertEqual(audit._gates(self.delta, self.ci), (False, False))

    def test_cluster_bootstrap(self):
        x = np.random.default_rng(128).integers(2049, size=(4, 6, 48)) / 32
        indices = np.random.default_rng(905005).integers(48, size=(4096, 48))
        gain = x[:, :1] - x
        observed = gain[..., indices].mean(-1)
        expected = np.quantile(observed, [0.025, 0.975], axis=-1)
        np.testing.assert_allclose(
            audit._intervals(x), np.moveaxis(expected, 0, -1), rtol=0, atol=1e-12
        )

    def test_counts_twin_averages_seeds_and_tampering(self):
        pred = np.zeros((4, 48, 6, 2, 128, 8), dtype=np.int8)
        for c, arm in np.ndindex(4, 6):
            failures = int(32 * (1 + self.delta[c, arm]))
            pred[c, :, arm, 1, : failures // 8] = 1
        expected = {
            "hits": 63 - self.delta,
            "delta": self.delta,
            "ci": self.ci,
            "passed": True,
            "strong": True,
        }
        fake = (np.zeros((2, 128, 8), dtype=bool), None)
        with patch.object(audit, "_targets", return_value=fake) as targets:
            audit.check({"pred": pred}, expected)
            self.assertEqual(targets.call_count, 192)
            self.assertEqual(
                {call.args for call in targets.call_args_list},
                {(90470000 + 1000 * j, c) for c in range(4) for j in range(48)},
            )
            with self.assertRaises(AssertionError):
                audit.check({"pred": pred}, expected | {"strong": False})
            with self.assertRaises(AssertionError):
                audit.check(
                    {"pred": pred}, expected | {"hits": expected["hits"] + 0.001}
                )
            with self.assertRaises(ValueError):
                audit.check({"pred": pred}, expected | {"edge": np.ones((4, 6))})

    def test_reject_wrong_sample_size_and_nonbinary(self):
        pred = np.zeros((4, 48, 6, 2, 128, 8), dtype=np.int64)
        with self.assertRaises(ValueError):
            audit.check({"pred": pred[:, :24]}, {})
        pred[0, 3, 0, 1, 111, 5] = -1
        with self.assertRaises(ValueError):
            audit.check({"pred": pred}, {})

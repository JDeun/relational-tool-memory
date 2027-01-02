"""Synthetic R5816 checks for transfer alignment, strict pair order and cost gates."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_failure_log_memory as task
import rtm_failure_log_memory_score as score
import rtm_failure_log_risk as economics


class TestMemoryScore(unittest.TestCase):
    def test_named_controls_and_invalid_rows(self):
        self.assertEqual(
            score.ARMS, (*task.ARMS, "balanced", "ignore", "trigram", "centroid")
        )
        for x in (np.zeros((11, 8)), np.full((11, 16), np.nan), np.full((11, 16), 1.1)):
            with self.assertRaises(ValueError):
                score.align(x)
        with self.assertRaises(ValueError):
            score.evaluate(np.zeros((2, 15, 8, 2)))

    def test_inverse_order_preserves_arms_and_setting_pairs(self):
        original = np.arange(11 * 16, dtype=float).reshape(11, 16) / 176
        shuffled = original[:, task.order()]
        expected = original[:, 8:].reshape(11, 4, 2)
        np.testing.assert_array_equal(score.align(shuffled), expected)
        shuffled[:, :8] = 1
        np.testing.assert_array_equal(score.align(shuffled), expected)

    def test_equal_tool_weights_and_strict_order(self):
        p = np.full((2, 15, 4, 2), 0.5)
        p[0, 0, :3] = [0, 1]
        p[1, 0, :2] = [0.4, 0.6]
        p[:, 4, 0] = [1, 0]
        p[:, 5, 2] = [0.25, 0.25]
        p.flags.writeable = False
        result = score.evaluate(p)
        # Derive the mean from single-pair risks, with no inference from held labels.
        ideal, blind, weak = economics.assess([[0, 1], [0.5, 0.5], [0.4, 0.6]], 0.25)[
            "risk"
        ]
        self.assertEqual(result["test"].shape, (2, 15))
        np.testing.assert_allclose(
            result["test"][:, 0],
            [(3 * ideal + blind) / 4, (weak + blind) / 2],
            rtol=0,
            atol=1e-12,
        )
        np.testing.assert_array_equal(result["paired"], (p[..., 1] > p[..., 0]).sum(-1))
        expected = result["test"][:, 1:] - result["test"][:, :1]
        np.testing.assert_allclose(result["margin"], expected, atol=1e-14, rtol=0)
        self.assertTrue((expected >= 0.001).all())
        np.testing.assert_array_equal(result["passed"], [True, False])
        np.testing.assert_array_equal(result["harm"], [True, False])

    def test_each_control_and_inclusive_margin_but_strict_harm(self):
        p = np.full((2, 15, 4, 2), 0.5)
        p[:, 0] = [0.2, 0.8]
        main = np.full(p.shape[:-1], 0.001)
        main[:, 0] = 0
        null = np.full_like(main, 0.05)
        null[:, 12] = 0  # Ignore, after all eleven memory arms and balanced.
        null[0, 0] = 0.001
        null[1, 0] = np.nextafter(0.001, np.inf)

        def synthetic(probabilities, error):
            self.assertEqual(probabilities.shape, p.shape)
            self.assertIn(error, (0.25, 0.5))
            return {
                "risk": main if error == 0.25 else null,
                "actions": np.zeros((*main.shape, 2, 1), dtype=np.uint8),
                "rates": np.broadcast_to([1.0, 0, 0], (*main.shape, 3)),
                "cost": np.zeros((*main.shape, 1)),
            }

        with patch.object(economics, "assess", side_effect=synthetic):
            result = score.evaluate(p)
            np.testing.assert_array_equal(result["passed"], [True, True])
            np.testing.assert_array_equal(result["harm"], [False, True])
            for arm in range(1, 15):
                with self.subTest(control=arm):
                    main[1, arm] = np.nextafter(0.001, 0)
                    result = score.evaluate(p)
                    np.testing.assert_array_equal(result["passed"], [True, False])
                    main[1, arm] = 0.001

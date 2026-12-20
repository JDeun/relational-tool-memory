"""Synthetic checks for the two-stage inspection budget and broken relation."""

import unittest

import numpy as np
import rtm_peer_score as score


class PeerScoreTests(unittest.TestCase):
    def test_remaining(self):
        self.assertAlmostEqual(score.residual(8, 1), 5.6 - 1 + 0.3**8)
        np.testing.assert_allclose(score.residual(2, [0, 1, 2]), [1.4, 0.49, 0])

    def test_no_peer_leakage(self):
        v = {
            "action": np.broadcast_to(
                np.arange(1, 3)[None, None, :, None], (2, 7, 2, 136)
            )
        }
        h = {"truth": np.ones((48, 16)), "past": np.ones((2, 48, 16))}
        result, _ = score.low_errors(v, h)
        count = score.residual(8, 1)
        q = score.plan.p.Q
        np.testing.assert_allclose(result[:, :8, 2], count / 2, rtol=0, atol=1e-12)
        np.testing.assert_allclose(result[0, 5, 0, 0, 0], count * 2 * q * (1 - q))
        h["past"] *= -1
        rev, _ = score.low_errors(v, h)
        np.testing.assert_array_equal(rev, result)

    def test_loop_and_sender_are_both_required(self):
        v = score.prev.s.table()
        v["bits"][1, 1, 3] = 1
        with self.assertRaisesRegex(ValueError, "Two-step repair"):
            score.verify_tools(v)
        v = score.prev.s.table()
        v["bits"][0, 2, 1] = 1
        with self.assertRaisesRegex(ValueError, "Two-step repair"):
            score.verify_tools(v)

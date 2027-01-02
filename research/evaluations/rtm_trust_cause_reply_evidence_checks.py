"""Guard timing, direction and fixed-dose controls for R1698–1700."""

import unittest

import numpy as np
import rtm_trust_cause_reply_evidence as trial


class ReplyEvidence(unittest.TestCase):
    def test_reset_ignore_check_and_no_future(self):
        t = np.array([-1, 1, 1, 1, 4, 4, 6, 7])
        a = np.array([0.2, 0.9, 0.5, 0.4, 0.1, 0.2, 0.5, 0.1])
        b = np.array([0.9, 0.4, 0.25, 0.8, 0.9, 0.4, 0.1, 0.3])
        result = trial.cumulative(a, b, t)
        np.testing.assert_allclose(
            result, np.log([1, 1, 2, 1, 1, 0.5, 1, 1]), atol=1e-14, rtol=0
        )
        for i in range(1, len(a) + 1):
            np.testing.assert_array_equal(
                trial.cumulative(a[:i], b[:i], t[:i]), result[:i]
            )
        np.testing.assert_allclose(
            trial.cumulative(b, a, t), -result, atol=1e-14, rtol=0
        )

    def test_overshoot_and_ties(self):
        d = np.array([0.1, -0.2, 0.1, -0.2, 0.1, 0, 0.1])
        move = np.array([-0.1, 0.21, -0.09, 0.2, 0.1, -0.2, -1e-13])
        np.testing.assert_array_equal(trial.fractions.partition(d, move), [3, 1])

    def test_known_outcome_slope(self):
        off = np.zeros((2, 4, 2))
        off[0, 1, 1] = 0.2
        off[0, 2, 0] = 0.8
        off[1, 3, 0] = 1
        rows = trial.fractions.forecasts(off, np.array([-0.8, 0]))
        np.testing.assert_allclose(
            rows[:, 0], [1, 0.6, 0.4, 0.3, 0.2, 0.1], atol=1e-12, rtol=0
        )
        np.testing.assert_array_equal(rows[:, 1], np.zeros(6))

    def test_reconstruct_predictions(self):
        import rtm_trust_cause_reply_evidence_score as score

        _, values, sign = score.read(
            "181c053348ce411854abd39c057ecb4c56a7a08fe0271ef4a71811f99b44a290"
        )
        self.assertEqual(len(values), 12)
        self.assertEqual(sign.shape, (8, 32, 64))

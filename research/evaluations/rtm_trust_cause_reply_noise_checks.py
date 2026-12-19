"""Validate single-reply recovery, abstention before the first check and paired risk."""

import unittest

import numpy as np
import rtm_trust_cause_reply_noise_score as study


class NoiseChecks(unittest.TestCase):
    def test_one_received_bit(self):
        z = np.eye(2)[:, None, :]
        q = np.array([0.75, 0.25])
        omit = np.broadcast_to(np.array([0.75, 0.25]), z.shape)
        seen = np.ones(2, bool)
        for rate in study.trial.RATES:
            actual = study.trial.single(z, omit, q, seen, rate)
            ref = study.trial.check(z, z[::-1], q, q[::-1], seen, rate)
            np.testing.assert_allclose(actual, ref, atol=1e-12, rtol=0)

    def test_no_observation_and_endpoints(self):
        q = np.array([0.0, 0.1, 0.9])
        with np.errstate(invalid="raise", divide="raise"):
            np.testing.assert_array_equal(
                study.trial.discount(q, q > 0, 0.0), [0.0, 0.0, 0.0]
            )
            np.testing.assert_array_equal(
                study.trial.discount(q, q > 0, 0.5), [0.0, 1.0, 1.0]
            )
            w = study.trial.discount(q, q > 0, 0.01)
            self.assertGreater(w[1], w[2])

    def test_weight_loss_not_prediction(self):
        y = np.array([0.0, 1.0])
        p = np.array([[0.0, 1.0], [1.0, 0.0]])
        for rate in study.RATES:
            np.testing.assert_array_equal(study.expected(p, y, rate), np.full(2, rate))

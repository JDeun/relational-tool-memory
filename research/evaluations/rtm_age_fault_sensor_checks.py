"""R1096. Direct enumeration of the two noisy reports and degenerate cases."""

import unittest

import numpy as np
import rtm_age_fault_sensor as audit


class SensorTests(unittest.TestCase):
    def test_binary_channel(self):
        rng = np.random.default_rng(109601)
        joint = rng.dirichlet([1, 2, 3, 4], size=64).reshape(64, 2, 2)
        fault = rng.random(64) < 0.3
        packed = np.column_stack((joint[:, :, 1], joint.sum(-1)))
        for e in audit.RATES:
            pred, prob, count = audit.sensor(packed, fault, e)
            self.assertEqual(count, 0)
            for answer in (0, 1):
                for j, case in enumerate(joint):
                    full = [
                        (y, case[f, y] * (e if answer != f else 1 - e))
                        for f in (0, 1)
                        for y in (0, 1)
                    ]
                    self.assertAlmostEqual(
                        pred[answer, j],
                        sum(y * q for y, q in full) / sum(q for y, q in full),
                    )
                    self.assertAlmostEqual(
                        prob[answer, j], e if fault[j] != answer else 1 - e
                    )
            np.testing.assert_allclose(prob.sum(0), 1, atol=1e-12, rtol=0)
            if e == 0.5:
                np.testing.assert_allclose(pred[0], pred[1], atol=1e-12, rtol=0)

    def test_zero_support(self):
        z = np.array([[0, 0.8, 0, 1], [0.2, 0, 1, 0]])
        truth = np.array([False, True])
        pred, _, count = audit.sensor(z, truth, 0)
        self.assertEqual(count, 2)
        np.testing.assert_allclose(pred, [[0.8, 0.2]] * 2, atol=1e-12, rtol=0)
        self.assertEqual(audit.sensor(z, ~truth, 0)[2], 0)

    def test_expected_loss_is_not_squared_mean(self):
        p, w, _ = audit.sensor(np.array([[0, 0.5, 0.5, 0.5]]), np.array([True]), 0.25)
        expected = (w * p**2).sum()
        self.assertAlmostEqual(expected, 0.4375)
        self.assertGreater(expected, (w * p).sum() ** 2)

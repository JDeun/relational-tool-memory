"""R2342–2347. Conditional probabilities, information and prospective weights."""

import unittest

import numpy as np
import rtm_carry_online_current_alarm_resolution as run


class Resolution(unittest.TestCase):
    def test_certain_and_independent(self):
        for e in (0.0, 0.1, 1.0):
            joint = np.outer([1 - e, e], [0.25, 0.5, 0.125, 0.125])
            np.testing.assert_allclose(run.value(joint), 0.0, atol=1e-14)
        self.assertFalse(run.weights(np.zeros((2, 4)), 0.0).any())

    def test_perfect_resolution(self):
        joint = np.array([[0.5, 0, 0, 0], [0, 0, 0.5, 0]])
        v = run.value(joint)
        np.testing.assert_array_equal(v, [0.25, 0, 0.25, 0])
        np.testing.assert_array_equal(run.value(joint[::-1]), v)
        np.testing.assert_array_equal(run.weights(v, 0.5), v)

    def test_direct_brier_expectation(self):
        rng = np.random.default_rng(234201)
        joint = rng.dirichlet(np.ones(8), size=75).reshape(75, 2, 4)
        prior = joint.sum(1)
        post = joint / joint.sum(2, keepdims=True)
        y = np.eye(4)[None, None, :, :]
        gain = (y - prior[:, None, None, :]) ** 2 - (y - post[:, :, None, :]) ** 2
        explicit = (joint[..., None] * gain).sum((1, 2))
        np.testing.assert_allclose(run.value(joint), explicit, atol=1e-14, rtol=0)

    def test_quantile(self):
        v = np.broadcast_to(np.arange(3), (128, 9, 3))
        self.assertEqual(run.quantile(v, 0.5), 1)
        self.assertEqual(run.quantile(v, 0.85), 2)

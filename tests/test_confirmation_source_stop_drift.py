import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_stop_drift as s


class DriftTest(unittest.TestCase):
    def test_history(self):
        q = np.array([0.05, 0.35, 0.65, 0.95])
        h = s.histories(q)
        np.testing.assert_allclose(h[2], h[0, ::-1][[1, 0, 3, 2]], atol=1e-14)
        np.testing.assert_allclose(
            h[1], np.broadcast_to(h[0].mean(0), h[1].shape), atol=1e-14
        )
        np.testing.assert_allclose(h, h[..., ::-1], atol=1e-14)
        for bad in ([0.1, 0.2], [0.1, 0.8, 0.9], [0.5, 0.5], [0.9, 0.1]):
            with self.assertRaises(ValueError):
                s.histories(np.array(bad))

    def test_actions(self):
        q = np.array([0.08, 0.37, 0.63, 0.92])
        policy = np.zeros((2, 4, 9, 9, 13), bool)
        policy[0, :, :3] = True
        policy[1, :, 0, :, 4] = True
        loss = np.zeros((2, 9, 9, 13, len(q)))
        loss[:] = np.arange(9)[:, None, None] / 8.0
        x, d = s.forward(policy, loss, q)
        np.testing.assert_allclose(d[0], 3.0, atol=1e-13)
        np.testing.assert_allclose(d[1], np.broadcast_to(q**4, d[1].shape), atol=1e-13)
        np.testing.assert_allclose(
            x, 0.5 + d * s.old.COST[None, :, None, None], atol=1e-13
        )
        policy[1, :, 8] = True
        with self.assertRaises(ValueError):
            s.forward(policy, loss, q)

    def test_independent_backward(self):
        rng = np.random.default_rng(570100)
        q = np.array([0.08, 0.21, 0.45, 0.55, 0.79, 0.92])
        policy = (rng.random((3, 4, 9, 9, 13)) < 0.7) & s.trial.MASK
        policy[:, :, 8] = False
        loss = rng.random((3, 9, 9, 13, len(q))) * s.trial.MASK[None, ..., None]
        val, _ = s.forward(policy, loss, q)
        np.testing.assert_allclose(
            val, s.reverse.audit(policy, loss, q), atol=1e-13, rtol=0
        )

    def test_gate_and_crossover(self):
        x = np.full((2, 3, len(s.ARMS), 4, 3, len(s.RATES)), 0.25)
        x[:, :, 0, :, 0] = 0.24
        x[:, :, 0, :, 1] = 0.28
        x[:, :, 0, :, 2] = 0.249
        mean, gates, cuts = s.summary(x)
        self.assertEqual(mean.shape, (2, 3, 4, 3, len(s.ARMS)))
        np.testing.assert_allclose(cuts[..., 0], 0.25)
        np.testing.assert_array_equal(cuts[..., 1], -1.0)
        np.testing.assert_array_equal(gates[..., 1, 0], True)
        np.testing.assert_array_equal(gates[..., 0, 1:], True)

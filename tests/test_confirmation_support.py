import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_support as m


class Sequential(unittest.TestCase):
    def test_pause_restore_pause(self):
        a = np.array([-1.0, -2.0, -3.0, -1.0, -0.5, -0.4, -2.0, -3.0])
        z = np.tile(a, (1, 2, 1, 1))
        z[:, 1, :, :-1] = np.nan
        trace = m.trajectory(z, np.array([0, 7]))
        self.assertFalse(trace[:, 1].any())
        seq = trace[0, 0, 0]
        np.testing.assert_array_equal(seq[:, 1], [0, 0, 1, 1, 1, 0, 0, 1])
        np.testing.assert_array_equal(seq[:, 2], [0, 0, 1, 1, 1, 1, 1, 1])
        pred = np.ones((12, 3, len(a)))
        pred[-1] = 0
        act, masks = m.switches(pred, seq)
        np.testing.assert_array_equal(act[0, 0], [1, 1, 0, 0, 0, 1, 1, 0])
        np.testing.assert_array_equal(act[-2, 0], [1, 1, 0, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(act[-1, 0], [1, 0, 0, 1, 1, 1, 0, 0])
        np.testing.assert_array_equal(masks.sum(0), 1)
        np.testing.assert_array_equal(masks[2], [0, 0, 0, 0, 0, 1, 1, 0])

    def test_no_future_dependence(self):
        gen = np.random.default_rng(125)
        a = -gen.random((2, 3, 2, 20))
        due = np.array([0, 3, 14])
        full = m.trajectory(a, due)
        for cut in range(1, 20):
            b = a.copy()
            b[..., cut:] = -3.0
            np.testing.assert_array_equal(
                full[..., :cut, :], m.trajectory(b, due)[..., :cut, :]
            )

    def test_likelihood(self):
        q0 = np.array([0.4, 0.25])
        before = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [4.0, 5.0]])
        probs = np.array([q0, [0.3, 0.1], [0.2, 0.6], [0.1, 0.2]])
        after = before * probs
        ratios = np.log(np.stack([before, after], axis=1))
        logits = ratios - ratios[0]
        q, err = m.verify_log(
            q0, np.stack((logits[1], logits[3] - logits[2])), logits[2]
        )
        np.testing.assert_allclose(np.exp(q), after.sum(0) / before.sum(0))
        self.assertLess(err, 1e-12)
        with self.assertRaises(ValueError):
            m.verify_log(q0 * 0, np.zeros((2, 2, 2)), np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            m.verify_log(q0, np.zeros((2, 2, 2)), np.array([[0.0, 0.0], [10.0, 10.0]]))

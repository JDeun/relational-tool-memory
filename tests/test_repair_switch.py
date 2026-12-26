import unittest

import numpy as np
import rtm_repair_switch_verify as v


class Switching(unittest.TestCase):
    def test_times(self):
        w = v.plan.schedule()
        np.testing.assert_array_equal(w[1::2], 1 - w[::2])
        np.testing.assert_array_equal(w[[0, 2, 4]].sum(-1), [0, 88, 48])
        self.assertEqual(w.shape, (6, 128))
        np.testing.assert_array_equal(w[4, [39, 40, 87, 88]], [0, 1, 1, 0])

    def test_gate(self):
        avg = np.zeros((2, 3, 2, 2, 13, 4))
        avg[..., 2] = 0.12
        avg[:, 1:, :, :, -1, 2] = 0.15
        win = np.zeros((2, 3, 6, 2, 2, 13, 4))
        win[1, 2, 5, 1, 0, 0, 2] = 0.131
        avg[0, 0, 1, 1, -1, 2] = 0.10
        d = v.detail.gates(avg, win)
        self.assertEqual(d["passed"].sum(), 6)
        self.assertFalse(d["distinct"].any())

    def test_feedback(self):
        g = np.array([0.0, 0.5, 1.0])
        p = np.array([0.99, 0.8])
        fail = np.zeros((2, 3))
        obs = np.array([[0.25, 0.75], [0.25, 0.25], [0.0, 0.50]])
        act = np.zeros((2, 3), int)
        trans = v.kernel.transfers(g, p, 0)

        def perform(obs):
            return v.kernel.transition(act, g, (fail, obs), trans)

        np.testing.assert_allclose(perform(obs)[0], np.eye(3))
        act[0] = 2
        t, r = perform(obs)
        np.testing.assert_allclose(r[:, 1], 0.25)
        changed = obs.copy()
        changed[1:, 1] = [0.75, 0]
        np.testing.assert_allclose(perform(changed)[0], t)
        changed[1:, 0] = [0, 0.25]
        self.assertGreater(np.max(np.abs(perform(changed)[0] - t)), 0.1)

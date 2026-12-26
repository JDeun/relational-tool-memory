import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_component as c


class ComponentTests(unittest.TestCase):
    def test_joint_gate(self):
        scores = np.ones((2, 12, 3))
        scores[:, 0, :2] = 0.1
        scores[:, 0, 2] = 1.0
        scores[:, 1:, 2] = 0.0
        self.assertTrue(c.decisions(scores)[0].all())
        for k in c.CONTROL:
            x = scores.copy()
            x[:, k, 1] = 0.1
            flags, _w = c.decisions(x)
            self.assertFalse(flags[:, 2].any())
            self.assertTrue(flags[:, :2].all())
        scores[0, 8, 0] = 0.10005
        scores[1, 11, 0] = 0.1
        np.testing.assert_array_equal(
            c.decisions(scores)[0], [[True, False, False], [False, False, False]]
        )

    def test_equal_constant_features(self):
        x = np.full((8, 2673, 8), 0.75)
        pairs = np.zeros((64, 128, 2), int)
        w, p = c.readouts(x, pairs, np.tile([0.2, 0.3], (64, 1)))
        self.assertEqual(w.shape, (64, 8, 9))
        np.testing.assert_array_equal(p, 0.5)

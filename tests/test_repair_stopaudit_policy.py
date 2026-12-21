import unittest

import numpy as np
import rtm_repair_stopaudit_policy as p
from rtm_repair_stopaudit_check import rebuild


class Plan(unittest.TestCase):
    def test_actions(self):
        q = np.random.default_rng(7195).uniform(size=(4, 16))
        q[:, :3] = [0, 0.5, 1]
        c = np.linspace(0, 1, 17)
        m = np.tile(
            p.H[:, :, None, None] * np.array([1, -1])[None, None, :, None],
            (1, 1, 1, 16),
        )
        states = p.old.states(q, m, np.stack((c, c)))
        got = p.choose(q, c, m, states)
        calls, state = rebuild(q, c)
        np.testing.assert_array_equal(got["calls"], calls)
        np.testing.assert_array_equal(got["state"], state)
        self.assertTrue((calls[:, :, :, :, 0] == calls[:, :, :, :, 1]).all())
        states[0, 0, 0, 0, 0, 1, 0] ^= 1
        with self.assertRaises(ValueError):
            p.choose(q, c, m, states)

    def test_endpoints(self):
        np.testing.assert_array_equal(p.risk(np.eye(4)), 0)
        self.assertAlmostEqual(p.risk(np.full(4, 0.25)), 0.5)

import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_onset as m


class OnsetTest(unittest.TestCase):
    def test_incidence(self):
        rng = np.random.default_rng(5527)
        for h in (np.zeros((63, 2)), rng.uniform(0, 0.03, (63, 2))):
            old, none = m.masses(h)
            flat, _ = m.flatten(h)
            event, still = m.masses(flat)
            np.testing.assert_allclose(
                event, np.broadcast_to(old.mean(0), old.shape), rtol=0, atol=1e-13
            )
            self.assertAlmostEqual(none, still)
            np.testing.assert_allclose(m.flatten(flat)[0], flat, rtol=0, atol=1e-13)

    def test_no_stable(self):
        h = np.zeros((63, 2))
        h[0] = [0.7, 0.3]
        flat, _ = m.flatten(h)
        np.testing.assert_allclose(flat[-1], h[0])
        np.testing.assert_allclose(m.masses(flat)[0].sum(0), h[0])

    def test_invalid(self):
        for h in (np.ones((63, 2)), np.zeros((64, 2)), -np.ones((63, 2))):
            with self.assertRaises(ValueError):
                m.flatten(h)
        with self.assertRaises(ValueError):
            m.path(8)

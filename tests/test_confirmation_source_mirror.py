import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_mirror as m


class MirrorTests(unittest.TestCase):
    def test_signatures(self):
        sig, laws = m.distributions(np.array([0.2, 0.45]))
        self.assertEqual(laws.shape, (2, 2673, 3, 2))
        np.testing.assert_array_equal(sig[0], [[5, 6, 3], [11, 5, 2], [9, 7, 1]])
        for state in sig.reshape(-1, 3):
            self.assertEqual(m.broad._prior()[tuple(state)], 0.0)

    def test_label_inversion(self):
        _, laws = m.distributions(np.array([0.27, 0.55]))
        p = np.full((2, 2673), 0.5)
        p[1] = 0.7
        np.testing.assert_allclose(m.risk(laws, p), [[0.25, 0.29], [0.25, 0.29]])
        risk = m.risk(laws, np.linspace(0, 1, 2673))
        self.assertGreater(risk.mean(), 0.25)
        with self.assertRaises(AssertionError):
            m.risk(laws[[0, 0]], np.linspace(0, 1, 2673))
        with self.assertRaises(ValueError):
            m.risk(laws, np.full(2673, np.nan))

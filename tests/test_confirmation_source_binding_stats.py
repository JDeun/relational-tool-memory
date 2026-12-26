import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_binding_stats as s


class PairedInference(unittest.TestCase):
    def test_pair_stratum_repeat(self):
        x = np.zeros((2048, 3, 5, 2))
        x[..., 0] = np.arange(2048)[:, None, None] % 128
        x[:, 0, 0, 1] = np.arange(2048) / 2048
        x[:, 2, 1, 1] = -x[:, 0, 0, 1]
        ci, r = s.intervals(x)
        np.testing.assert_array_equal(ci[:, :, 0], 63.5)
        np.testing.assert_array_equal(r[:, 0, 0, 1], -r[:, 2, 1, 1])
        first = (
            np.random.default_rng(5667).integers(16, size=(128, 16)) * 128
            + np.arange(128)[:, None]
        )
        np.testing.assert_array_equal(r[0], x[first].mean((0, 1)))

    def test_control_sign_and_strict_boundary(self):
        ci = np.ones((3, 5, 2, 2))
        ci[:, 4, :, 0] = -0.004
        yes = s.gates(ci)
        self.assertTrue(yes["usesRelation"] and yes["closeToDirect"])
        self.assertFalse(yes["beatsDirect"])
        ci[0, 4, 1, 0] = -0.005
        ci[2, 2, 0, 0] = 0.0
        self.assertFalse(any(s.gates(ci).values()))

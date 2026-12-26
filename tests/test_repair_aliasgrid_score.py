import unittest

import numpy as np
import rtm_repair_aliasgrid_score as s


class Gate(unittest.TestCase):
    def test_steady_and_coarse_excluded(self):
        reference = np.full((2, 65, 4), 0.08)
        trial = np.full((6, 2, 2, 65), 0.079)
        trial[:2] = 0.04
        trial[2:, :, :, ::64] = 0
        out = s.assess(trial, reference)
        np.testing.assert_allclose(out["mean"][2:], 0.079)
        self.assertTrue(out["stable"].all())
        self.assertTrue(out["accepted"][:2].all())
        self.assertFalse(out["accepted"][2:].any())

    def test_boundary_count_and_column_winner(self):
        test = np.full((6, 2, 2, 65), 0.075)
        ref = np.full((2, 65, 4), 0.08)
        ref[:, 1:23, 1] = 0.073
        out = s.assess(test, ref)
        self.assertTrue((out["gain"] > 0.002).all())
        self.assertTrue((out["wins"] == 41).all())
        self.assertFalse(out["accepted"].any())
        test[-1, 1] += 0.0005
        np.testing.assert_array_equal(s.assess(test, ref)["stable"], [True, False])

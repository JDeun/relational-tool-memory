import unittest

import numpy as np
import rtm_repair_memocenter_score as s
import rtm_repair_memocenter_verify as verify
from test_repair_memocenter_policy import panel


class PairedTest(unittest.TestCase):
    def test_independent(self):
        d, r = panel()
        z = s.p.policy(d, r)
        y = s.evaluate(z)
        verify.verify(d, r, z, y)
        np.testing.assert_array_equal(y["different"], y["allDifferent"][:, 5])

    def test_perfect(self):
        z = s.p.policy(*panel())
        z["paths"][:] = 0
        z["paths"][..., 0] = np.array([1, -1])[:, None]
        z["votes"] = np.where(
            z["use"][..., None, None, None, None],
            z["paths"],
            np.array([1, -1])[:, None, None, None],
        )
        y = s.evaluate(z)
        self.assertTrue(y["passed"].all())
        np.testing.assert_array_equal(y["function"][..., 0], 1)
        np.testing.assert_array_equal(y["different"], 512)
        np.testing.assert_array_equal(y["p"], 2 / 65536)
        np.testing.assert_array_equal(y["helped"], 256)
        np.testing.assert_array_equal(y["harmed"], 0)

    def test_changed_route(self):
        z = s.p.policy(*panel())
        z["votes"][0] = 0
        with self.assertRaises(ValueError):
            s.evaluate(z)

    def test_active(self):
        z = s.p.policy(*panel())
        self.assertFalse(s.saturation(z)["unsaturated"].any())
        z["relation"][:] = 1
        z["scales"][:, :, ::2] = 0.75
        self.assertTrue(s.saturation(z)["unsaturated"].all())
        z["scales"][:, 0] = 2.0
        np.testing.assert_array_equal(s.saturation(z)["extreme"], 0.5)
        self.assertFalse(s.saturation(z)["unsaturated"].any())

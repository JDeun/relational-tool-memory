import unittest

import numpy as np
import rtm_repair_memoprecisedrift_policy as p


class Tests(unittest.TestCase):
    def test_forecast(self):
        for i, j in np.ndindex(9, 5):
            x = p.estimates(i, j)
            np.testing.assert_allclose(
                x, 1 - np.array(p.estimates(8 - i, 4 - j)), rtol=0, atol=1e-13
            )
        self.assertLess(p.estimates(8, 0)[0], p.estimates(8, 0)[3])
        with self.assertRaises(ValueError):
            p.estimates(2, 6)

    def test_replicate(self):
        x = p.policy()["action"]
        np.testing.assert_allclose(
            x[0][:, :, [1, 4, 5]],
            p.old.policy()["action"][:, :, [4, 0, 2]],
            atol=1e-12,
            rtol=0,
        )
        np.testing.assert_allclose(x[0, :, :, 2], x[1, :, :, 2], atol=1e-12, rtol=0)

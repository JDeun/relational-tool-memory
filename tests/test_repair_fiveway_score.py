import unittest

import numpy as np
import rtm_repair_fiveway_score as s


class Panel(unittest.TestCase):
    def test_holdout(self):
        x = np.tile(np.array(list(np.ndindex(8, 2, 8))), (5, 1, 1))
        x[..., 2] %= 2
        z = np.zeros((5, 2, 4, 128, 85), np.int8)
        z[0, ..., 5] = 1 - 2 * x[0, :, 2]
        state = np.zeros((5, *s.p.base.PATH), int)
        r = s.integrate(
            x, {"raw": z, "state": state, "calls": state}, np.ones((5, 5, 17)) / 17
        )
        self.assertFalse(r["chosen"][:, 0].any())
        self.assertTrue((r["chosen"][:, 1:] == 1).all())
        self.assertTrue((r["group"] == 0.5).all())
        np.testing.assert_allclose(r["stats"], np.tile([1, 0.3, 32], (5, 1)))
        self.assertFalse(r["robust"].any())

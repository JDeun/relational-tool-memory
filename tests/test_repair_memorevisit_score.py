import unittest

import numpy as np
import rtm_repair_memorevisit_score as s
from test_repair_memofit_policy import panel


class ReplayTest(unittest.TestCase):
    def test_recount(self):
        x = s.p.prior.policy(*panel())
        y = s.evaluate(s.p.policy(x))
        np.testing.assert_array_equal(y["found"][:, 3:], 0.5)
        np.testing.assert_array_equal(
            y["expected"][..., [13, 15]], s.fit.evaluate(x)["expected"][..., [0, 12]]
        )
        np.testing.assert_allclose(y["mix"][:, 3], y["mix"][:, 4:6].mean(-1))

    def test_truth_after(self):
        x = s.p.policy(s.p.prior.policy(*panel()))
        for i, j in np.ndindex(2, 2):
            x["actions"][:, :, :, i, j, 3] = 1 - 2 * i
            x["actions"][:, :, :, i, j, 4] = 1 - 2 * j
        y = s.evaluate(x)
        np.testing.assert_array_equal(y["expected"][..., 6], 1)
        np.testing.assert_array_equal(y["conflict"][..., 6], 1)

    def test_control(self):
        x = s.p.policy(s.p.prior.policy(*panel()))
        x["pick"].fill(3)
        with self.assertRaises(ValueError):
            s.evaluate(x)

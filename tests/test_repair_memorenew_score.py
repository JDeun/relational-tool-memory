import unittest

import numpy as np
import rtm_repair_memorenew_score as s
from test_repair_memosigned_policy import panel


class NewTest(unittest.TestCase):
    def test_ideal(self):
        z = s.p.policy(s.p.prior.policy(*panel()))
        x = z["paths"]
        x.fill(0)
        for a, b in np.ndindex(2, 2):
            x[..., a, b, 1, :] = 1 - 2 * a
            x[..., a, b, 2, :] = 1 - 2 * b
        y = s.evaluate(z)
        np.testing.assert_allclose(y["conflict"][0], y["source"])
        np.testing.assert_array_equal(y["source"][:, 6], 0.5)
        self.assertTrue((y["source"][:, 4] > 0.5).all())
        np.testing.assert_allclose(
            y["usage"][:, 0] @ [0.75, 0.25], y["usage"][:, 1] @ [0.75, 0.25]
        )
        self.assertFalse(y["passed"][:, 6:].any())

    def test_broken(self):
        z = s.p.policy(s.p.prior.policy(*panel()))
        z["coin"][0] += 1
        with self.assertRaises(AssertionError):
            s.evaluate(z)

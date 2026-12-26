import unittest

import numpy as np
import rtm_repair_memocouple_score as s


class AffineTest(unittest.TestCase):
    def setup_panel(self):
        rng = np.random.default_rng(7501)
        v = rng.integers(-1, 2, size=(3, 32, 2, 2, 2, 2, 2, 2, 2, 3), dtype=np.int8)
        v[..., 1, :, :, :] = v[..., 0, ::-1, ::-1, :]
        return s.p.policy(
            {
                "votes": v,
                "groups": np.arange(32).reshape(4, 8).T,
                "rates": s.p.prior.RATES,
            }
        )

    def test_bounds(self):
        z = self.setup_panel()
        x = s.evaluate(z)
        self.assertTrue((x["freeBounds"][..., 0] <= x["bounds"][..., 0] + 1e-14).all())
        self.assertTrue((x["freeBounds"][..., 1] >= x["bounds"][..., 1] - 1e-14).all())
        self.assertEqual(x["gain"].shape, (3, 2, 5, 16, 2))

    def test_invalid(self):
        z = self.setup_panel()
        z["votes"][..., 0, :, :, :] = 1
        with self.assertRaises(AssertionError):
            s.evaluate(z)

    def test_tie(self):
        z = self.setup_panel()
        z["votes"][:] = 0
        x = s.evaluate(z)
        np.testing.assert_array_equal(x["negative"], False)
        np.testing.assert_array_equal(x["valid"], False)
        np.testing.assert_allclose(x["fixed"], 0.5)

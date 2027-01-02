import unittest

import numpy as np
import rtm_repair_memocert_policy as p
import rtm_repair_memofrozen_policy as source
from test_repair_memofrozen_policy import panel


def sample():
    return source.policy(*panel())


class ReliabilityTest(unittest.TestCase):
    def test_no_contrast(self):
        old = sample()
        old["margin"][:] = 0
        old["paths"][:] = 0
        c, r, n = p.fit(old)
        np.testing.assert_array_equal(c, 0)
        np.testing.assert_array_equal(n[..., 0], 32)
        np.testing.assert_array_equal(r[..., 0], 22 / 40)
        np.testing.assert_array_equal(r[..., 1], 0.75)

    def test_weighting(self):
        old = sample()
        a = old["margin"]
        a[:, :16] = np.array([1.0, -1.0])[:, None]
        a[:, 16:] = np.array([-2.0, 2.0])[:, None]
        old["paths"] = p.choose(a)
        c, r, n = p.fit(old)
        np.testing.assert_array_equal(c, 1.5)
        np.testing.assert_array_equal(n, 16)
        np.testing.assert_allclose(r[..., 0], 22 / 24)
        np.testing.assert_allclose(r[..., 1], 6 / 24)

    def test_frozen(self):
        x = sample()
        z = p.policy(x, x)
        np.testing.assert_array_equal(z["votes"][..., 0], z["votes"][..., 4])
        np.testing.assert_array_equal(z["use"][..., 0], z["use"][..., 4])
        x["margin"][0, 0, 0, 0, 0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            p.fit(x)

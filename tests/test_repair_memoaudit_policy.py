import unittest

import numpy as np
import rtm_repair_memoaudit_policy as p
from test_repair_memoselect_policy import panel


def example():
    d, r = panel()
    for k, x in enumerate(r):
        x["audited"][0, :, :3] *= -1
    z = p.reader.policy(d, r)
    return {
        "paths": p.actions(z, r),
        "groups": np.arange(32).reshape(4, 8).T,
        "methods": np.array(p.METHODS),
        "rates": p.RATES,
    }


class AuditTest(unittest.TestCase):
    def test_history(self):
        self.assertEqual(p.rerun().shape, (32, 2, 3))

    def test_hidden(self):
        z = example()["paths"]
        np.testing.assert_array_equal(z[..., 0, 0], z[..., 0, 4])
        np.testing.assert_array_equal(z[..., 0, 4], z[..., 2, 4])
        np.testing.assert_array_equal(z[..., 0, 1, 5:], z[..., 1, 1, 5:])
        np.testing.assert_array_equal(z[:, :, :, 0, :, 2, 5:], z[:, :, :, 1, :, 2, 5:])

    def test_sides(self):
        d, r = panel()
        x = p.reader.policy(d, r)
        z = p.actions(x, r)
        np.testing.assert_array_equal(z[..., 0, :4], z[..., 2, :4])
        r[0]["audited"][0, 5, 3, 0, 0, 0] += 100
        r[0]["audited"][0, 0, 3, 1, 0, 0] -= 100
        r[0]["audited"][0, 3, 3, 1, 0, 0] -= 100
        with self.assertRaises(AssertionError):
            p.actions(x, r)

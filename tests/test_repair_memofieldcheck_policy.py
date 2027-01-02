import unittest

import numpy as np
import rtm_repair_memofieldcheck_policy as p


class Transfer(unittest.TestCase):
    def test_separation(self):
        rng = np.random.default_rng(7810)
        x, y = [{"margins": rng.normal(size=(2, 64, 2, 2, 11))} for i in range(2)]
        a = p.route(x, y)
        y["margins"][:, 0] *= -4
        b = p.route(x, y)
        for key in ("beta", "scale"):
            np.testing.assert_array_equal(a[key], b[key])
        np.testing.assert_array_equal(a["order"][:, 4:], b["order"][:, 4:])
        np.testing.assert_array_equal(a["margins"][:, 1:], b["margins"][:, 1:])

    def test_alternate(self):
        row = ["(3, 4)", "7", "12"]
        q = ["(6, 7)", "13", "42"]
        coef = np.arange(10.0)
        a = p.transfer(row, q, coef)
        b = p.transfer(row, [q[0], q[2], q[1]], coef)
        np.testing.assert_array_equal(a, -b)
        row[1] = "100"
        self.assertEqual(p.transfer(row, q, coef)[1], a[1])
        self.assertNotEqual(a[0], a[1])

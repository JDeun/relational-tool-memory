import unittest

import numpy as np
import rtm_repair_memodelta_policy as p
from rtm_repair_memobind_policy import policy
from test_repair_memobind_policy import synthetic


def data():
    d, r = synthetic()
    return policy(d, r), r


class MovementTest(unittest.TestCase):
    def test_difference(self):
        z, r = data()
        a = p.policy(z, r)
        np.testing.assert_array_equal(a["paths"][..., 0], a["paths"][..., 7])
        np.testing.assert_allclose(
            a["margins"][..., 0] + a["base"], a["margins"][..., 1]
        )
        for k in (0, 1):
            for i in range(10):
                t = a["paths"][k, i]
                np.testing.assert_array_equal(t[..., 2], z["choices"][k, i, ..., 4])

    def test_shift(self):
        r = {"logits": np.zeros((10, 2, 1024, 2))}
        r["logits"][:, :, ::2, 0] = 10
        r["logits"][2, :, ::2, 0] -= 2
        y, _ = p.margins(r, np.zeros((32, 2)))
        self.assertTrue((y[..., 0] == -2).all())
        self.assertTrue((y[..., 1] == 8).all())

    def test_changed_control(self):
        z, r = data()
        z["votes"][..., 5] = 0
        with self.assertRaises(ValueError):
            p.policy(z, r)

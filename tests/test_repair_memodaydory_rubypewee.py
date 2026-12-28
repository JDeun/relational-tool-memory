import unittest

import numpy as np
import rtm_repair_memodaydory_rubypewee as r


class Head(unittest.TestCase):
    def test_clear(self):
        ctx = (r.c.EMPTY, r.c.EMPTY, r.layer3.UNIFORM, np.array([0.3, 0.2, -0.1]), 0.8)
        w = r.clear(ctx)
        np.testing.assert_array_equal(w[3], [0.3, 0.2, 0.0])
        self.assertEqual(w[4], 0.0)
        self.assertIs(w[2], r.c.EMPTY)
        self.assertEqual(ctx[3][2], -0.1)

    def test_mask(self):
        par = {
            "loc": np.ones(3),
            "sd": np.array([0.4, 0.3, 0.8]),
            "ridge": np.vstack([np.ones(3), np.eye(3)]),
            "beta": 4.0,
        }
        np.testing.assert_allclose(
            r.fit.logits(np.ones(3), par, "forget"), r.fit.logits(np.zeros(3), par)
        )

import unittest

import numpy as np
import rtm_repair_memodelta_score as s
from test_repair_memodelta_policy import data


class ScoreTest(unittest.TestCase):
    def test_all_unchanged(self):
        z = s.p.policy(*data())
        z["paths"][:] = 0
        z["votes"][:] = 0
        a = s.evaluate(z)
        self.assertTrue((a["categories"] == [512, 0, 0, 0]).all())
        self.assertTrue((a["accuracy"] == 0.5).all())
        self.assertTrue((a["adjusted"] == 1).all())
        self.assertFalse(a["predicted"].any())

    def test_bias(self):
        z = s.p.policy(*data())
        z["paths"][..., 0] = np.array([1, -1])
        z["paths"][..., 2] = z["paths"][..., 0]
        z["paths"][..., 1] = 1
        a = s.evaluate(z)
        self.assertTrue((a["categories"] == [256, 256, 0, 0]).all())
        self.assertTrue(a["predicted"].all())
        np.testing.assert_array_equal(a["functionOnly"][:, :3], [[1, 0.5, 1]] * 2)

    def test_reject_alias(self):
        z = s.p.policy(*data())
        z["methods"] = z["methods"][::-1]
        with self.assertRaises(ValueError):
            s.evaluate(z)

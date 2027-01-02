import unittest

import numpy as np
import rtm_repair_memoskiptest_policy as p
from test_repair_memopriority_policy import example


class OldFeedbackTest(unittest.TestCase):
    def test_mapping(self):
        x, _ = example()
        x["margin"][..., 6, 6] = 2
        x["margin"][..., 2, 6] = -1
        x["paths"] = p.source.choose(x["margin"])
        z = p.actions(x)
        self.assertEqual(z["readers"][0], "previous feedback")
        self.assertTrue(z["repeat"][:, 0].all())
        np.testing.assert_array_equal(z["past"][:, 0], 1)

    def test_order(self):
        x, _ = example()
        x["methods"] = x["methods"][::-1]
        with self.assertRaises(ValueError):
            p.actions(x)

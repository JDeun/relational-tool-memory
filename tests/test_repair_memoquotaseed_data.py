import unittest

import numpy as np
import rtm_repair_memoquotaseed_data as d


class Fresh(unittest.TestCase):
    def test_public(self):
        x = d.report()[1]
        a = d.public(x)
        self.assertNotIn(d.base.SEED, d.SEEDS)
        self.assertEqual(len(set(d.SEEDS)), 3)
        self.assertEqual(set(a) - set(d.base.public(x)), {"seeds", "randomSteps"})
        self.assertTrue((a["randomSteps"] < 64).all())
        self.assertFalse(np.array_equal(a["randomSteps"], a["steps"]))
        np.testing.assert_array_equal(a["randomSteps"][::2], a["steps"][::2])
        x["seeds"][0] = 0
        with self.assertRaises(AssertionError):
            d.public(x)

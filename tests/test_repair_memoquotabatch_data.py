import unittest

import numpy as np
import rtm_repair_memoquotabatch_data as p


class SameExamples(unittest.TestCase):
    def test_public(self):
        old = p.public(p.io.load(p.base.DEST, p.PINS[8056]))
        new = p.public(p.report()[1])
        self.assertEqual(old.keys(), new.keys())
        np.testing.assert_array_equal(old["steps"][::2], new["steps"][::2])
        self.assertFalse(np.array_equal(old["steps"], new["steps"]))
        for k in old.keys() - {"steps"}:
            np.testing.assert_array_equal(old[k], new[k])

import unittest

import numpy as np
import rtm_repair_memoquotapair_data as p


class Identical(unittest.TestCase):
    def test_public(self):
        old = p.public(p.io.load(p.base.DEST, p.PINS[8041]))
        new = p.public(p.report()[1])
        self.assertEqual(old.keys(), new.keys())
        for k in old:
            np.testing.assert_array_equal(old[k], new[k])

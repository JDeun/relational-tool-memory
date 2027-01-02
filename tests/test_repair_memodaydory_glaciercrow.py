import unittest

import numpy as np
import rtm_repair_memodaydory_glaciercrow as a


class Bundle(unittest.TestCase):
    def test_mask(self):
        code = np.arange(256)
        q = a.canonical(code)
        self.assertEqual(int((q == 255).sum()), 25)
        np.testing.assert_array_equal(a.fast.selected(code), a.fast.selected(q))
        np.testing.assert_array_equal(q, a.canonical(q))

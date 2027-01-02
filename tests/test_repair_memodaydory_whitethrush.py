import unittest

import numpy as np
import rtm_repair_memodaydory_whitethrush as r


class RowGate(unittest.TestCase):
    def test_split(self):
        n, c, e = r.trial(105199001)
        self.assertTrue(0 < n < 64 and c > 0 and e < 1.0e-10)

    def test_ties(self):
        a = np.ones((1, 11))
        g = (a, a * 0.0, a)
        self.assertFalse(r.choose(None, g, (0.0, 1, 0.0), True)[0].any())
        val = r.choose(None, g, (-2.0, 1, 0.0), True)[1]
        np.testing.assert_array_equal(val[0, :, 0].numpy() * 12, np.arange(1, 5))

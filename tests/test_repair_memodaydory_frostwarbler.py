import unittest

import numpy as np
import rtm_repair_memodaydory_frostwarbler as m


class Kernel(unittest.TestCase):
    def test_zero(self):
        self.assertTrue(np.all(m.kernel(0.6)[:, :, 40] == 1 / 16))
        self.assertTrue(np.array_equal(m.index(m.S), np.arange(16)))

    def test_sum(self):
        np.testing.assert_allclose(m.kernel(0.52).sum(0), 1)

    def test_reference(self):
        self.assertEqual(len(m.trial(88199001)), 6)

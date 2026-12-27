import unittest

import numpy as np
import rtm_repair_memodaydory_goldenquail as t


class Factors(unittest.TestCase):
    def test_index(self):
        np.testing.assert_array_equal(t.encode(t.R), np.arange(64))

    def test_odd(self):
        a = t.matrix(t.model(*t.WORLDS[0]))
        np.testing.assert_allclose(a, -a[::-1])
        np.testing.assert_allclose(a, a[:, ::-1])

    def test_fair(self):
        z, a, c = t.truth((0.75, 0.0, (2, 1, 1)))
        self.assertAlmostEqual(float(z.sum()), 1.0)
        self.assertEqual(float(np.abs(a).sum() + np.abs(c).sum()), 0.0)

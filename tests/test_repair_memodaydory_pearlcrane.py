import unittest

import numpy as np
import rtm_repair_memodaydory_pearlcrane as t


class Discovery(unittest.TestCase):
    def test_candidates(self):
        self.assertEqual(len(t.OPTIONS), 28)
        h = np.random.default_rng(87119).integers(20, size=(8, 8))
        np.testing.assert_allclose(t.decode(t.freq(h), t.OPTIONS).sum(1), 1)

    def test_generate(self):
        p = t.g.law(t.g.SIG)
        np.testing.assert_allclose(t.decode(p @ t.SIG, [0, 2, 6]), p)
        np.testing.assert_array_equal(t.select(p * 1000, p), [0, 2, 6])

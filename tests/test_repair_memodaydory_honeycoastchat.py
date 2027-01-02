import unittest

import numpy as np
import rtm_repair_memodaydory_honeycoastchat as i


class TestLikelihood(unittest.TestCase):
    def test_mle(self):
        self.assertEqual(i.mle(np.ones(20)), 0.5)
        self.assertEqual(i.mle(np.zeros(20)), 0.0)
        self.assertEqual(i.mle(np.ones(20) * 2), 1.0)
        self.assertAlmostEqual(i.mle(np.array([3.0, 0.0])), 0.25)

    def test_paired(self):
        model = i.b.fit(163756001)
        for size in (6, 8):
            tab, _ = i.h.triples(model[2].kernel, size)
            args = (163756100 + size, 128, size, model, tab, i.r.POS, 0.75)
            v, _ = i.past(*args, True)
            np.testing.assert_array_equal(v, i.past(*args, False))

    def test_unscaled(self):
        f = np.array([[[0]], [[2]]])
        d = np.array([[[3]], [[1]]])
        np.testing.assert_array_equal(i.likelihood(f, d), [0.0, 2.0])

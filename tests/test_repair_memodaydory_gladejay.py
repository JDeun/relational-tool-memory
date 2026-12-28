import unittest

import numpy as np
import rtm_repair_memodaydory_gladejay as t


class Training(unittest.TestCase):
    def test_truth(self):
        np.testing.assert_allclose(t.law(t.SIG).sum(1), 1)
        self.assertAlmostEqual(t.law(t.SIG[:1])[0, 0], 0.8 * 0.8 * 0.85)
        np.testing.assert_array_equal(t.ID[t.c.LIFE @ t.CODES], np.arange(8))

    def test_observations(self):
        rng = np.random.default_rng(87114)
        x, p = t.archive(rng, 32, True)
        self.assertTrue(((p < 0).sum(1) == 1).all())
        np.testing.assert_allclose(t.fit(x, p).sum(1), 1)

    def test_two(self):
        (x, z), key = t.panel(np.random.default_rng(87115), 0, 4)
        out = t.evaluate(z, key, {"flat": t.law(x)})
        self.assertEqual(len(out["flat"]["both"]), 9)

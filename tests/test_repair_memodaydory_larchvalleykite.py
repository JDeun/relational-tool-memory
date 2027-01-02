import unittest

import numpy as np
import rtm_repair_memodaydory_larchvalleykite as v


class TestPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, _ = v.train(157256001, 64)

    def test_edits(self):
        for k in range(8):
            s = v.trial(157256100 + k, k, self.model, 32)
            self.assertLessEqual(s["skip"][2], min(s["skip"][:2]))
            if k % 2:
                self.assertEqual(s["changed"], [0, 0])

    def test_masses(self):
        rng = np.random.default_rng(157256301)
        x = rng.random((8, 2, 6))
        x[:, :, 3:] *= x[:, :, :3]
        p = np.ones((8, 3, 9)) / 9
        out = v.masses(x, p)
        self.assertEqual(out.shape, (8, 3, 16, 4))
        self.assertTrue((out >= 0).all())

    def test_no_information(self):
        x = np.ones((10, 2, 6))
        x[:, :, 3:] *= 0.45
        p = np.ones((10, 3, 9)) / 9
        ok, win = v.certificate(
            (x, x * 0.25, x * 0.75), np.full((10, 2), 2), np.arange(10) % 2, p
        )
        self.assertTrue(ok.all())
        np.testing.assert_array_equal(win, np.arange(10) % 2)

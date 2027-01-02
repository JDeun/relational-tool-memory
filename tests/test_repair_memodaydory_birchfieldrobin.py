import unittest

import numpy as np
import rtm_repair_memodaydory_birchfieldrobin as h


class TestRevision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trained = h.train(165556001)

    def test_exact(self):
        for k in h.a.CASES:
            z, err = h.trial(165556100 + k, k, self.trained, 64)
            self.assertLess(err, 2.0e-12)
            self.assertEqual(z["memory"], z["residual"])

    def test_revert(self):
        log = np.random.default_rng(165556002).integers(1, 6, (16, 64))
        np.testing.assert_array_equal(h.edit(h.edit(log)), log)
        np.testing.assert_array_equal(h.edit(log)[:12], log[:12])

    def test_counts(self):
        self.assertEqual(len(set(h.schedule())), 48)

    def test_time(self):
        model, params = self.trained
        for j, key in enumerate(h.ARMS):
            row = h.exercise(h.job(165556200 + j, j, 64), model, params[j], key)
            self.assertEqual(len(row[0]), 8)

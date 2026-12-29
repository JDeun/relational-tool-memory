import unittest

import numpy as np
import rtm_repair_memodaydory_birchpoolfinch as h


class TestRevision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trained = h.train(167556001)

    def test_exact(self):
        for k in h.a.CASES:
            z, err = h.trial(167556100 + k, k, self.trained, 64)
            self.assertLess(err, 2.0e-12)
            self.assertEqual(z["memory"], z["residual"])

    def test_revert(self):
        log = h.ctx.draw(167556002, 3, 32).obs
        np.testing.assert_array_equal(h.edit(h.edit(log)).old, log.old)
        np.testing.assert_array_equal(h.edit(log).old[:2], log.old[:2])

    def test_counts(self):
        self.assertEqual(len(set(h.schedule())), 48)

    def test_time(self):
        model, params = self.trained
        for j, key in enumerate(h.ARMS):
            row = h.exercise(h.job(167556200 + j, j, 64), model, params, key)
            self.assertEqual(len(row[0]), 8)

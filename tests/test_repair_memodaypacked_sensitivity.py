import unittest

import numpy as np
import rtm_repair_memodaypacked_sensitivity as audit


class TestExclusions(unittest.TestCase):
    def test_paired_questions(self):
        truth = np.ones((4, 64, 4))
        pred = np.ones((2, 6, 4, 64, 4))
        pred[0, 1, :, [42, 51], :] = 0
        pred[1, 0, 1, 0, 0] = 0
        results = audit.exclusions(pred, truth)
        for n, loss in [(1024, 32), (992, 16), (928, 0)]:
            counts, diff = results[n]
            self.assertEqual(counts[0, 1], n - loss)
            self.assertEqual(diff[0, 1], -loss)
            self.assertEqual(diff[1, 5], 1)

    def test_reject_broadcast(self):
        with self.assertRaises(ValueError):
            audit.exclusions(np.ones((2, 1, 4, 64, 4)), np.ones((4, 64, 4)))

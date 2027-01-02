import unittest

import numpy as np
import rtm_repair_memodaydory_hazelcovehawk as c


class TestBounds(unittest.TestCase):
    def test_tie(self):
        y = np.array([[0.001, 0.999], [0.5 - 5.0e-11, 0.5 + 5.0e-11]])
        keep = np.array([True, False])
        _, valid = c.decisive(y, keep, np.zeros(2, int), np.zeros(2))
        self.assertFalse(valid.any())

    def test_anchors(self):
        z = 206356001
        trained = c.a.c.fit(z + 50)
        for k in (0, 1, 4, 7):
            v = c.trial(z + 100 * k, k, trained, 96)
            stats = v["info"]["cert"]
            self.assertEqual(stats[0], sum(stats[1:-1]))
            self.assertEqual(stats[0], v["info"]["fees"][2])

    def test_strong(self):
        y = np.array([[0.2, 0.8], [0.9, 0.1]])
        win, ok = c.decisive(y, np.zeros(2, bool), np.zeros(2, int), np.full(2, 0.04))
        np.testing.assert_array_equal(win, [1, 0])
        self.assertTrue(ok.all())

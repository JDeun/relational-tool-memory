import unittest

import numpy as np
import rtm_repair_memodaydory_larkspurtern as h


class Replay(unittest.TestCase):
    def test_events(self):
        model = h.c.fit(175756001)
        for k in range(8):
            h.trial(175756101 + k, k, model, 32)

    def test_schedule(self):
        self.assertEqual(len(set(h.schedule())), 48)

    def test_summary(self):
        s = h.c.fit(175756002)
        rows = [h.exercise(h.g.job(175756003, 0, 24), s, key) for key in h.ARMS[:5]]
        for t in rows:
            self.assertEqual(len(t[0]), 8)
            np.testing.assert_array_equal(t[1], rows[0][1])
            self.assertEqual(t[2:], rows[0][2:])

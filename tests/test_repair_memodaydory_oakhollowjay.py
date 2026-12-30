import unittest

import numpy as np
import rtm_repair_memodaydory_oakhollowjay as b


class Repair(unittest.TestCase):
    def test_corruption(self):
        data = b.Original(212156001, 0)
        y = np.ones(768, int)
        bad = data.record(y)
        self.assertEqual((bad != y).sum(), 160)
        np.testing.assert_array_equal(y[data.suspect], data.read(data.suspect))
        with self.assertRaises(AssertionError):
            data.read(data.suspect)

    def test_zeros(self):
        s = 212156002
        data = b.Original(s, 1)
        state = b.net.prior(s, 1, data.device)
        x, r, _ = state["events"]
        state["events"] = (x, r, data.record(np.zeros(768, int)))
        b.repair(state, data)
        self.assertEqual(state["delta"], 0)

    def test_round_trip(self):
        s = 212156004
        p = b.net.train(s)
        w = b.net.core.a.c.fit(s + 50)
        for k in (0, 3, 7):
            row = b.trial(s + 100 * k, k, w, b.net.core.sensor.learn(s), p, 48)
            self.assertEqual(row["scores"]["undo"], row["scores"]["dirty"])
            self.assertEqual(row["info"]["verified"][0], 256)
            self.assertEqual(len(row["info"]["unseen"]), 68)

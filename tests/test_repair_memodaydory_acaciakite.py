import unittest

import numpy as np
import rtm_repair_memodaydory_acaciakite as q


class Lock(unittest.TestCase):
    def test_correct(self):
        rng = np.random.default_rng(80799011)
        dev = q.c.draw(rng, 16, 7)
        net = q.d.model(np.ones(16) / 16, [0.7, 0.5])
        runs = q.assess(dev, net, q.e.matrix(net))
        self.assertTrue(all(row["exact"] == [1] * 3 for row in runs.values()))

    def test_recommendation(self):
        rng = np.random.default_rng(80799012)
        t = rng.random((12, 9, 9, 22))
        i = np.zeros(12, int)
        p = q.e.Plan(i, np.tile([2, 4, 6], (12, 1)))
        held = q.lock(q.build(t, p), i + 1)
        np.testing.assert_array_equal(held[:, 25:], q.r.block(t, i, i + 6))
        self.assertFalse(np.array_equal(held[:, 25:], q.r.block(t, i, i + 2)))

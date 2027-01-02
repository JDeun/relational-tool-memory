import unittest

import numpy as np
import rtm_repair_memopickprobe_policy as p


class Schedule(unittest.TestCase):
    def test_replay(self):
        h = p.pre.decide(("(2, 2)", "4"), ("(2, 2)", "(8, 10)"), ("(7, 8)", "15", "56"))
        order, scores = p.one(h)
        self.assertEqual(order, [-1, 0, 1, 1, -1, -1])
        np.testing.assert_allclose(scores, [0, 0.5])
        h["votes"][-1] += 1
        with self.assertRaises(ValueError):
            p.one(h)

    def test_tie(self):
        h = p.pre.decide(("(2, 2)", "4"), ("(3, 4)", "(4, 3)"), ("(7, 8)", "15", "56"))
        self.assertEqual(p.one(h)[0], [0, 0, 0, 1, -1, 0])

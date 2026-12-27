import unittest

import rtm_repair_memodaydory_blackbird as v


class Vote(unittest.TestCase):
    def test_early(self):
        self.assertEqual(v.decide([], 1, "pivot", None), (False, 0))
        self.assertEqual(v.decide([2, 3, 1], 2, "pivot", lambda i: i != 2), (True, 2))

    def test_trace(self):
        trace = []

        def read(i):
            trace.append(i)
            return i in (0, 2, 4)

        self.assertEqual(v.decide([5, 4, 3, 2, 1], 3, "pivot", read), (True, 5))
        self.assertEqual(trace, [2, 1, 3, 4, 0])

    def test_controls(self):
        decision, cost = v.validate([4, 1, 3, 2], 3, [True, False, True, True])
        self.assertTrue(decision)
        self.assertEqual(cost["high"], 3)
        self.assertEqual(cost["low"], 4)

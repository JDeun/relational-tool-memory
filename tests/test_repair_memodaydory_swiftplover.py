import unittest

import rtm_repair_memodaydory_swiftplover as a

Q = a.Q


class Laws(unittest.TestCase):
    def test_joint(self):
        for s in a.SIG:
            row = a.joint(Q(3, 5), s)
            self.assertEqual(sum(row), 1)
            self.assertEqual(a.optimal(row), [Q(1, 2), Q(1, 2), Q(2, 5)])

    def test_weak(self):
        p = a.solve(Q(1, 5), Q(1, 10), Q(1, 2), Q(4, 5))
        self.assertEqual(p[4], p[5])

import unittest

import rtm_repair_memodaydory_yellowwren as y


class Replay(unittest.TestCase):
    def test_boundary(self):
        for signs, a, b in [((1, 1), 52, 85), ((1, 1, 1), 367, 496)]:
            p = y.replay(y.m.prior(y.m.Q(1, 2)), signs)
            self.assertEqual(p[0] - p[1], y.m.Q(a, b))

    def test_external(self):
        self.assertEqual(y.review(y.m.Q(1))["changed"], 0)

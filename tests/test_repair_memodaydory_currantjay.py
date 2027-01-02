import unittest

import rtm_repair_memodaydory_currantjay as q


class Prior(unittest.TestCase):
    def test_check(self):
        self.assertEqual(
            q.solve(q.Q(1, 20), q.Q(1, 10))[2:],
            (q.Q(1471, 12500), q.Q(183, 2500), q.Q(69, 1000), q.Q(2117, 50000)),
        )

    def test_no_flip(self):
        self.assertEqual(q.two(q.Q(0), q.Q(1, 4)), (0, 0))

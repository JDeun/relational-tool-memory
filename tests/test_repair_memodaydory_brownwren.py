import unittest

import rtm_repair_memodaydory_brownwren as b


class Identify(unittest.TestCase):
    def test_flip(self):
        w = (b.Q(1, 4), b.Q(1, 8), b.Q(3, 4))
        self.assertEqual(b.identify(b.reports(w, (0, 0, 1, 1))), w)

    def test_sum(self):
        self.assertEqual(sum(b.reports(b.A, b.B).values()), 1)

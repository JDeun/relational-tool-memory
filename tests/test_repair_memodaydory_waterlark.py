import unittest

import rtm_repair_memodaydory_waterlark as w


class Symmetry(unittest.TestCase):
    def test_reverse(self):
        self.assertEqual(w.s.same(w.s.Q(3, 4), 0), w.s.Q(1, 4))
        self.assertEqual(w.s.same(w.s.Q(3, 4), w.s.Q(1, 2)), w.s.Q(1, 2))

import unittest

import rtm_repair_memodaydory_stormcrow as s


class Measure(unittest.TestCase):
    def test_adjacent(self):
        law = s.law((s.P[1], s.Q(-1, 2), s.E[0]), (1,))
        self.assertEqual(law[1, 1], s.Q(23, 128))

    def test_iid(self):
        self.assertIsNone(s.recover(s.law((s.P[1], 0, s.E[1]), (1, 1))))

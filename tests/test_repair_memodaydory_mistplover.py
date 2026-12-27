import unittest

import rtm_repair_memodaydory_mistplover as m


class Timing(unittest.TestCase):
    def test_random(self):
        self.assertEqual(m.chain(0, 16, 0, 3), (m.TOTAL // 64, 0))

    def test_reversed(self):
        z, a = m.chain(5, 30, 14, 5)
        self.assertEqual(m.chain(58, 30, 14, 5), (z, -a))

    def test_link(self):
        self.assertEqual(m.label((4, 2, -1), "probability"), m.Q(5, 8))

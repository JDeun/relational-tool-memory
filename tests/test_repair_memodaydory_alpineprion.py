import unittest

import rtm_repair_memodaydory_alpineprion as a


class Exact(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(len(a.BASIS), 28)
        self.assertEqual(sum(a.ev(h) for h in a.counts(1)), 1)
        self.assertEqual(a.ev((2,) + (0,) * 7), a.Q(3, 80))

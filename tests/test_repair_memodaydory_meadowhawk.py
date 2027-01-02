import unittest

import rtm_repair_memodaydory_meadowhawk as m


class UnknownQuality(unittest.TestCase):
    def test_confounded(self):
        a = m.add(m.ZERO, 1, 1)
        self.assertEqual(m.decide(a, m.MIX)[0], (None,) * 4)
        self.assertEqual(m.decide(m.add(a, 4, 0), m.FIRM)[0][1], 1)
        self.assertIsNone(m.decide(m.add(a, 4, 0), m.MIX)[0][1])

    def test_empty(self):
        self.assertEqual(m.trial(1, m.FIRM, 1)["first"], -1)

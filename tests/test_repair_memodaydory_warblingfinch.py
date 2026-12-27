import unittest

import rtm_repair_memodaydory_warblingfinch as s


class Writes(unittest.TestCase):
    def test_faults(self):
        q = s.Register(1, 1)
        self.assertEqual(q.write(1), 1)
        self.assertEqual(q.read(), 0)
        self.assertEqual(q.diagnostic(0, 0), 1)
        self.assertEqual(q.diagnostic(1, 1), 1)
        self.assertEqual(q.read(), 0)

    def test_distinct(self):
        self.assertEqual(s.probe((1, 0, 0, 1), 1, 0), (1, 1))

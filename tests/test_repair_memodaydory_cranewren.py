import unittest

import rtm_repair_memodaydory_cranewren as t


class Distinguish(unittest.TestCase):
    def test_sensors(self):
        p, q = map(t.observed, t.P)
        self.assertEqual(t.marg(p), t.marg(q))
        self.assertEqual(t.marg(p), (t.Q(7, 20), t.Q(21, 40)))
        self.assertNotEqual(p, q)
        self.assertEqual(t.utility([p, q]), t.Q(2711, 4000))

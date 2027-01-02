import unittest

import rtm_repair_memodaydory_sandowl as s


class Signals(unittest.TestCase):
    def test_fair(self):
        self.assertEqual(set(s.table((s.Q(0),) * 6).values()), {s.Q(1, 64)})

    def test_same(self):
        t = s.table((s.Q(1),) * 6)
        self.assertEqual(t[(1,) * 6], s.Q(1, 2))
        self.assertEqual(t[(-1,) * 6], s.Q(1, 2))

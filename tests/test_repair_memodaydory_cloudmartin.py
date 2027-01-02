import unittest

import rtm_repair_memodaydory_cloudmartin as c


class Replay(unittest.TestCase):
    def test_hand(self):
        rows = c.history([0, 0, 0], False)
        p, w, a = c.replay(rows, {})
        self.assertEqual(p, tuple(c.Q(j, 448) for j in (49, 343, 7, 49)))
        self.assertEqual(w, 3)
        self.assertEqual(a[2], 0)
        p, w, a = c.replay(rows, {0: 1})
        self.assertEqual(p, tuple(c.Q(j, 400) for j in (343, 49, 1, 7)))
        self.assertEqual(w, 2)
        self.assertEqual(a[2], 1)
        with self.assertRaises(ValueError):
            c.replay(rows + ((0, 0, 0, 0),), {})

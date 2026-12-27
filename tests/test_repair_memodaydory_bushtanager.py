import unittest

import rtm_repair_memodaydory_bushtanager as b


class Identify(unittest.TestCase):
    def test_channel(self):
        p = b.law(b.Q(1), b.Q(-1), False)
        self.assertEqual(len(p), 4)
        self.assertTrue(
            all(h == -g and w == (u if g > 0 else v) for h, g, u, v, w in p)
        )

    def test_intervention(self):
        p = b.law(b.Q(1), 0, False, anchor=1)
        self.assertTrue(all(a * w == h for h, a, _, w in p))

import unittest

import rtm_repair_memodaydory_pearljay as p


class Identification(unittest.TestCase):
    def test_prev(self):
        a, b = p.branch((1,) * 6, 3, *p.CONFIG[0])
        self.assertGreater(a, abs(b))

    def test_sign(self):
        r = (1, 1, -1, 1, -1, 1)
        self.assertEqual(
            p.weights(r, p.Q(1, 2)), p.weights(tuple(-x for x in r), p.Q(1, 2))
        )
        self.assertEqual(p.flip(p.flip(r)), r)

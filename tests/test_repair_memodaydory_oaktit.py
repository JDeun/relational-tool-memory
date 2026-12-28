import unittest

import rtm_repair_memodaydory_oaktit as o


class Weigh(unittest.TestCase):
    def test_future(self):
        law = (7, 9, 8, 13)
        w = o.mass(law, 14)
        for a in range(6):
            l, r = (o.measure(w, law, a, x) for x in (-1, 1))
            self.assertEqual([x + y for x, y in zip(l, r)], [v * 512 for v in w])

    def test_update(self):
        self.assertEqual(o.put(7, 1, 0), 5)
        self.assertEqual(o.put(5, 1, 0), 5)

    def test_silent(self):
        self.assertEqual(o.classify((0, 0, 0, 0), 0)["ask"], "hold")

import unittest

import rtm_repair_memodaydory_grassowl as g


class Emission(unittest.TestCase):
    def test_conservation(self):
        for copy in (False, True):
            for rate in (5, 6):
                for s in g.d.S:
                    self.assertEqual(
                        sum(
                            g.weight(s, e, y, z, rate, copy)
                            for e in g.d.Y
                            for y in g.d.Y
                            for z in g.d.Y
                        ),
                        1024,
                    )

    def test_no_copy(self):
        for y in g.d.Y:
            for z in (0, *g.d.Y):
                p = (9, 5, 2)
                q, num = g.emitted(p, y, z, False)
                _, _, sign, base = g.d.branch(p, y, z)
                self.assertEqual(q, tuple(4 * x for x in base))
                self.assertEqual(num > 0, sign > 0)

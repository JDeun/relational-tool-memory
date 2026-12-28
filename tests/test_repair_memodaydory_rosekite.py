import unittest

import rtm_repair_memodaydory_rosekite as t


class Mixed(unittest.TestCase):
    def test_mass(self):
        a, b = t.Q(1, 50), t.Q(1, 5)
        l = t.s.law((a,), 3)
        r = t.s.law((b,), 3)
        for x, v in t.s.law((a, b), 3).items():
            self.assertEqual(
                v, tuple((p + q) / 2 for p, q in zip(l[x], r[x], strict=True))
            )

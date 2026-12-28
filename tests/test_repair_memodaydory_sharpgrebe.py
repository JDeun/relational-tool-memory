import unittest

import rtm_repair_memodaydory_sharpgrebe as s


class Common(unittest.TestCase):
    def test_law(self):
        for i, prob in enumerate((s.Q(13, 20), s.Q(7, 20))):
            d = s.joint(i)
            self.assertEqual(sum(map(sum, d.values())), 1)
            a, b = [
                sum(row[j] for k, row in d.items() if k[:2] == (-1, 1)) for j in (0, 1)
            ]
            self.assertEqual(b / (a + b), prob)
            self.assertEqual(a + b, s.Q(5, 32))

import unittest

import rtm_repair_memodaydory_topazgull as f


class Directions(unittest.TestCase):
    def test_inverse(self):
        x = list(range(8))
        self.assertEqual(f.apply(f.invert(x)), x)

    def test_interference(self):
        self.assertEqual(f.apply(f.invert([1] + [0] * 7))[:6], [1] + [0] * 5)

import unittest

import rtm_repair_memodaydory_galena as g


class TestGalena(unittest.TestCase):
    def test_unobserved(self):
        a = g.forecast([0, 0, 1, 1, 0], [1, 0, 1, 1, 0], g.Q(1, 3))
        self.assertEqual(a[1], (0, 0))
        self.assertEqual(a[2], a[0])

    def test_projection(self):
        a = g.forecast([0, 0, 1, 1, 0], [4, 1, 3, 2, 2], g.Q(1, 4))
        self.assertEqual(a[1], (0, g.Q(1, 4)))
        self.assertEqual(a[3][0], g.Q(1, 4))

    def test_device_weight(self):
        t = g.estimate([0] * 40 + [1] * 40, [[2, 1, 1, 1, 1] * 8] * 2)
        self.assertEqual(t[0], t[1])
        self.assertEqual(t[0][0][0], t[0][0][1])

    def test_coverage(self):
        with self.assertRaises(ValueError):
            g.forecast([0] * 5, [0] * 5, 0)

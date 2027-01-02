import unittest

import rtm_repair_memodaydory_lavender as l


class TestInputs(unittest.TestCase):
    def test_unregistered(self):
        with self.assertRaises(ValueError):
            l.prepare(-1)

    def test_coefficients(self):
        a, x, y, w = l.records(7, [None] * 2)
        self.assertEqual(a.shape, (128, 6))
        self.assertTrue(bool((x != y).all()))
        self.assertTrue(bool(((w > 0) & (w < 1)).all()))

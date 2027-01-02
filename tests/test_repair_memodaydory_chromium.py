import unittest

import rtm_repair_memodaydory_chromium as c


class Chromium(unittest.TestCase):
    def test_cancel(self):
        self.assertEqual(c.pair(0, 2, 2), (c.Q(2, 9), 0))

    def test_unobserved(self):
        self.assertEqual(c.posterior((1, 1, -1, -1))[1], (0, 0, c.Q(-9, 25), 0))

    def test_consistency(self):
        self.assertEqual(c.joint((1, 1, -1, -1), (0, 0, 0)), 0)
        self.assertEqual(c.joint((1, 1, 1, 1), (c.Q(),) * 3), c.Q(1, 8))

    def test_anchor(self):
        self.assertEqual(
            c.posterior((1,) * 6)[1], (c.Q(12, 25), c.Q(12, 25), c.Q(9, 25), c.Q(4, 5))
        )

    def test_invalid(self):
        with self.assertRaises(ValueError):
            c.pair(1, 2, 3)

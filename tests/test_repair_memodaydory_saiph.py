import unittest

import rtm_repair_memodaydory_saiph as a


class TestStrength(unittest.TestCase):
    def test_reset(self):
        (u, d), (x, y) = a.moments((0, 1, 1), 0, 1)
        self.assertEqual(x, y)
        self.assertEqual(37 * u, 49 * d)

    def test_dependent(self):
        _, (u, d) = a.moments((0, 1, 0), 1, 1)
        self.assertEqual(37 * u, 49 * d)

    def test_inverse(self):
        self.assertEqual(a.inverse(0, 0), (1, 2))
        self.assertEqual(a.inverse(0, 1), (0, 36))
        self.assertEqual(a.inverse(1, 1), (36, 36))

    def test_counts(self):
        rows = list(a.likelihood(2))
        self.assertEqual(sum(r[0] for _, r in rows), 40000**2)

    def test_prior(self):
        self.assertEqual(a.prior([1] * 5), (30, 80))

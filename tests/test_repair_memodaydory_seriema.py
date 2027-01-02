import unittest

import rtm_repair_memodaydory_seriema as s


class Prior(unittest.TestCase):
    def test_neutral(self):
        self.assertEqual(s.posterior(0), 0.5)

    def test_mirror(self):
        self.assertAlmostEqual(s.posterior(7), 1 - s.posterior(-7))
        self.assertAlmostEqual(s.policy(0.75)[0], s.policy(0.25)[0])

    def test_mass(self):
        for h in range(1, 8):
            self.assertAlmostEqual(sum(s.policy(0.8, h)[1]), 1)

    def test_one(self):
        self.assertEqual(s.policy(1, 1)[0], (1 + s.R) / 2)

    def test_support(self):
        x = s.transition({0: 1}, s.P)
        self.assertGreater(x[1], x[-1])
        self.assertEqual(x[0], 0.5)

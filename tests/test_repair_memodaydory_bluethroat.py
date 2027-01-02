import unittest

import rtm_repair_memodaydory_bluethroat as b


class Timing(unittest.TestCase):
    def test_marginal(self):
        for (k, e, h), t in zip(b.GRID, b.TABLE, strict=True):
            self.assertAlmostEqual(b.test(t, t)["only"], e**2 + (1 - e) ** 2)
            for i in range(0, 32, 4):
                self.assertAlmostEqual(sum(t[0][i : i + 4]), sum(t[1][i : i + 4]))

    def test_zero(self):
        self.assertEqual(b.payoff(0.1, 0.1, 0.3, 0.5), 0.4)

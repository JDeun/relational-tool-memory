import unittest
from itertools import product

import rtm_repair_memodaydory_tiger as t


class Script:
    def __init__(self, s, draws):
        self.s = s
        self.draws = iter(draws)

    def choice(self, signs):
        return signs[signs.index(self.s)]

    def randrange(self, n):
        if n != 16:
            raise ValueError("expected sixteenths")
        return next(self.draws)


class Tiger(unittest.TestCase):
    def test_report_channels(self):
        # Hand-enumerate marginal thresholds with an injected coin.
        for a, b, s in product((-1, 1), repeat=3):
            rows = [t.observe(Script(s, [i] * 4), a, b) for i in range(16)]
            self.assertEqual(
                [sum(x) // 2 for x in zip(*rows, strict=True)],
                [6 * a - s, 5 * b + 2 * s, 5 * a * b - 2 * s, 7 * s],
            )

    def test_separate_coins(self):
        self.assertEqual(t.observe(Script(1, [12, 15, 11, 14]), 1, 1), (1, -1, -1, 1))

    def test_records(self):
        x = t.collect(Script(-1, [8] * 16), 1)
        for j, row in enumerate(x["records"]):
            self.assertEqual(set(row), {"id", "reports", "address"})
            self.assertEqual(row["id"], j)
            self.assertEqual(row["address"], j)
        self.assertEqual(x["counts"][2], [1, 0, 0, 0])
        self.assertEqual(x["counts"][4], [0, 1, 0, 0])
        self.assertEqual(x["counts"][8], [0, 0, 1, 0])
        self.assertEqual(x["counts"][14], [0, 0, 0, 1])
        self.assertEqual(sum(map(sum, x["counts"])), 4)

import unittest
from fractions import Fraction
from itertools import product

import rtm_repair_memodaydory_wren as wren


class TestWren(unittest.TestCase):
    def test_signed_sums_and_control_order(self):
        rows = [
            [1, -1, -1, 1] + [1, -1] * 4,
            [-1, -1, -1, 1] + [-1] * 8,
            [1, -1, -1, 1] + [-1] * 8,
        ]
        counts, sums = wren.count(rows)
        self.assertEqual((counts[1], counts[9], sum(counts)), (1, 2, 3))
        self.assertEqual(sums[1], [-1] * 8)
        self.assertEqual(sums[9], [0, -2] * 4)
        self.assertEqual(sums[0], [0] * 8)

    def test_products_and_smoothed_agreement(self):
        rows = [
            [x, y, r, t, 1, -x, y, r, -t, x * t, -y * r, x * y * r * t]
            for x, y, r, t in product((-1, 1), repeat=4)
        ]
        rows[0][5] *= -1
        fitted = wren.fit({"seed": 9, "rows": rows})
        self.assertEqual(fitted["seed"], 9)
        ports = fitted["ports"]
        self.assertEqual([p["mask"] for p in ports], [0, 1, 2, 4, 8, 9, 6, 15])
        self.assertEqual([p["sign"] for p in ports], [1, -1, 1, 1, -1, 1, -1, 1])
        self.assertEqual(ports[1]["correct"], 15)
        self.assertEqual(ports[1]["total"], 16)
        self.assertEqual(wren.reliability(ports[1]), Fraction(31, 34))
        self.assertEqual(wren.reliability(ports[0]), Fraction(33, 34))

    def test_lowest_mask_wins_including_zero_correlation(self):
        rows = [[s, s, 1, 1] + [-s] * 8 for s in (-1, 1)]
        port = wren.infer(*wren.count(rows))[0]
        self.assertEqual(port, {"mask": 1, "sign": -1, "correct": 2, "total": 2})
        rows = [[1] * 4 + [s] * 8 for s in (-1, 1)]
        port = wren.infer(*wren.count(rows))[0]
        self.assertEqual(port, {"mask": 0, "sign": 1, "correct": 1, "total": 2})
        self.assertEqual(wren.reliability(port), Fraction(1, 2))

"""Artificial paired sources, without the experiment's question generator."""

import unittest

import numpy as np
from rtm_repair_memodaydory_swap import evaluate
from rtm_repair_memodaydory_swapcheck import check


class TestSwap(unittest.TestCase):
    def setUp(self):
        self.layout = np.random.default_rng(7965).permutation(32).reshape(8, 4)
        ctx, q, lang = self.layout // 4, self.layout // 2 % 2, self.layout % 2
        first = ctx % 2 == 0
        self.y = np.stack((first, first ^ (q == ctx % 2)), axis=-1)
        accurate = np.where(self.y, 3.0, -3.0)
        self.a = np.stack(
            [
                accurate,
                -accurate,
                np.zeros_like(accurate),
                np.where(lang[..., None] == 1, -accurate, accurate),
            ]
        )

    def test_direction(self):
        d = evaluate(self.a, self.y, self.layout)
        self.assertEqual(d["hits"], [64, 0, 32, 32])
        self.assertEqual(d["pattern"], [16, 16, 0, 16])
        self.assertEqual(d["full"], [8, 0, 0, 0])
        self.assertEqual(d["changed"], [[16, 0], [16, 0], [0, 0], [16, 0]])
        self.assertEqual(d["complete"], [[8, 8], [0, 0], [0, 0], [8, 0]])
        self.assertEqual(d["both"], [[16, 16], [0, 0], [0, 8], [8, 8]])
        self.assertEqual(d["one"][2], [16, 0])
        self.assertEqual(d["translated"], [32, 32, 32, 0])

    def test_boundary(self):
        self.a[0, 0, 0, 0] *= -2 / 3
        self.a[0, 0, 0, 1] *= 0.5
        self.a[1] = np.where(self.y, 1.0, -1.0)
        d = evaluate(self.a, self.y, self.layout)
        self.assertEqual(d["strong"]["size"], 63)
        self.assertEqual(d["strong"]["rescued"][1], 1)
        self.assertEqual(d["weak"]["rescued"][1], 0)
        self.assertEqual(d["weak"]["size"], 1)
        self.assertEqual(
            d["strong"]["harmed"][3] + d["weak"]["harmed"][3],
            32 - int(self.layout[0, 0] % 2),
        )

    def test_invalid(self):
        b = self.a.copy()
        b[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            evaluate(b, self.y, self.layout)
        y = self.y.copy()
        y[0, 0, 0] ^= True
        for labels, order in [
            (y, self.layout),
            (np.zeros_like(self.y), self.layout),
            (self.y, self.layout * 0),
        ]:
            with self.assertRaises((ValueError, AssertionError)):
                evaluate(self.a, labels, order)

    def test_corruption(self):
        d = evaluate(self.a, self.y, self.layout)
        for key in (
            "both",
            "wrong",
            "one",
            "hits",
            "translated",
            "full",
            "changed",
            "pattern",
            "complete",
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(self.a, self.y, self.layout, {**d, key: np.asarray(d[key]) + 1})

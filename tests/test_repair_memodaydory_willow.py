import unittest
from fractions import Fraction as F
from math import log

import rtm_repair_memodaydory_willow as w


def toy():
    out = []
    for i in range(8):
        a, b = (0, 5) if i < 4 else (1, 3)
        out.append([int(z[a] == z[b]) * (i + 1) for z in w.fir.KEYS])
    return out


class Willow(unittest.TestCase):
    def test_information(self):
        self.assertAlmostEqual(w.mutual_information([7, 0, 0, 7]), log(2))
        self.assertEqual(w.mutual_information([1, 2, 3, 6]), 0)
        self.assertEqual(w.mutual_information([3, 0, 0, 0]), 0)

    def test_source_switch(self):
        freq = toy()
        self.assertEqual(w.select(freq), [(0, 5), (1, 3)])
        self.assertEqual(w.table(freq[0], (0, 5)), [32, 0, 0, 32])

    def test_equal_totals(self):
        out = w.smooth(toy())
        self.assertEqual(len(out), 8)
        self.assertEqual(len(set(map(sum, out))), 1)
        self.assertTrue(all(len(r) == 128 and min(r) > 0 for r in out))
        a, b, c, d = w.table(out[0], (0, 5))
        self.assertEqual((a, b, c, d), (65 * b, b, b, 65 * b))
        self.assertEqual(2 * w.fir.positive(out[2], 4), sum(out[2]))

    def test_tie(self):
        freq = [[1] * 128 for _ in range(8)]
        self.assertEqual(w.select(freq), [(0, 1)] * 2)
        self.assertEqual(len(set(w.smooth(freq)[0])), 1)

    def test_empty(self):
        with self.assertRaises(ValueError):
            w.smooth([[0] * 128 for _ in range(8)])

    def test_single_mix(self):
        # A balanced null toy table has no informative checks.
        states = w.fir.marginalize([[1] * 128 for _ in range(8)])
        example = w.policy(states, F(1, 4))
        self.assertEqual(example["q"], "1/4")
        self.assertEqual(len(example["targets"]), 264)
        self.assertTrue(
            all(a == 0 and len(set(v)) == 1 for _, a, v in example["targets"])
        )
        self.assertEqual(example["scores"]["adaptive"]["joint"], "1/4")

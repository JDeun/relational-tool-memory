"""Hand and two-tool likelihood checks for HONEYEATER."""

import unittest
from collections import Counter
from fractions import Fraction as F
from itertools import product

import rtm_repair_memodaydory_honeyeater as h


class HoneyeaterTest(unittest.TestCase):
    def test_thresholds(self):
        for a, b in ((1, 1), (7, 5), (1, 0), (0, 1), (43, 117)):
            label, limit = h.policy(a, b)
            self.assertEqual(label, int(a < b))
            for pair in h.w.observation("H", "ordinary"):
                t = h.w.posterior(pair, F(a, a + b))
                for j in range(1, 16):
                    self.assertEqual(
                        h.action(pair, j, limit), h.w.decision(F(j, 16), t)
                    )
        with self.assertRaises(ValueError):
            h.policy(0, 0)

    def test_cell_masses(self):
        error = F(3, 16)
        for env in h.ENVS:
            clear, flag, diff, conflict = h.emission(env, error)
            self.assertEqual(clear + flag, F(25, 32))
            self.assertEqual(diff + conflict, F(7, 32))
            self.assertEqual(conflict, F(7, 32) * error)
            self.assertEqual(sum(h.masses(env, error)), h.BASE)

    def test_ordered_likelihoods(self):
        rates = (F(1, 4), F(3, 16))
        expected = [Counter(), Counter()]
        for i, j in product(range(4), repeat=2):
            by_rate = [
                tuple(h.masses(env, r)[i] * h.masses(env, r)[j] for env in h.ENVS)
                for r in rates
            ]
            mixed = [sum(terms) for terms in zip(*by_rate, strict=True)]
            for dest, law in zip(expected, by_rate, strict=True):
                for env, count in enumerate(law):
                    dest[env, *h.policy(*mixed)] += count
        actual = h.integrate(2, rates)
        for counts, ref in zip(actual, expected, strict=True):
            self.assertEqual(counts["joint"], ref)

    def test_small_mixture(self):
        rows = h.evaluate(2, (F(1, 4), F(7, 16)))
        self.assertEqual(rows["histograms"], 10)
        for item in rows["byError"]:
            a = item["arms"]
            self.assertEqual(a["ignore"]["trainingFee"], 0)
            self.assertEqual(a["joint"]["trainingFee"], F(1, 32))
            self.assertEqual(a["ignore"]["map"], F(1, 2))
            self.assertEqual(a["ignore"]["gain"], 0)
            if item["error"] == F(1, 4):
                self.assertEqual(a["known"], a["quarter"])
        for k, avg in rows["mean"].items():
            for metric in ("hit", "buy", "net", "map", "gain"):
                self.assertEqual(
                    avg[metric], sum(r["arms"][k][metric] for r in rows["byError"]) / 2
                )


if __name__ == "__main__":
    unittest.main()

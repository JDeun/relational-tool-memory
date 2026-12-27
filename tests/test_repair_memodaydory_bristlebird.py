"""Independent hand checks outside the BRISTLEBIRD design grid."""

import unittest
from fractions import Fraction as F
from itertools import product

import rtm_repair_memodaydory_bristlebird as b


class BristlebirdTest(unittest.TestCase):
    groups = ((F(2, 3), F(1, 3), F()), (F(1, 6), F(1, 3), F(1, 2)))
    noise = F(1, 3)

    def test_noisy_reports(self):
        self.assertEqual(
            b.noisy(self.groups[0], self.noise), (F(4, 9), F(2, 9), F(1, 3))
        )
        self.assertEqual(
            b.noisy(self.groups[1], self.noise), (F(5, 18), F(7, 18), F(1, 3))
        )

    def test_disagreement_discards_only_one_flag(self):
        rows = {counts: p for counts, _, p in b.histories(2, self.groups, self.noise)}
        known, perfect = rows[1, 0, 1]
        self.assertEqual(known, F(8, 13))
        self.assertEqual(perfect, F(4, 5))
        self.assertEqual(rows[0, 1, 1][1], 0)
        self.assertEqual(rows[0, 0, 2], (F(1, 2), F(1, 2)))

    def test_exact_histories(self):
        # Four observable categories. Split disagreements by observed copy flag.
        data = []
        for ordinary, different, copied in self.groups:
            e = self.noise
            data.append(
                (
                    ordinary * (1 - e) + copied * e,
                    ordinary * e + copied * (1 - e),
                    different * (1 - e),
                    different * e,
                )
            )
        exact = {}
        for i, j in product(range(4), repeat=2):
            counts = tuple((min(i, 2), min(j, 2)).count(k) for k in range(3))
            for env, probs in enumerate(data):
                exact.setdefault(counts, [F(), F()])[env] += probs[i] * probs[j]
        for counts, mass, belief in b.histories(2, self.groups, self.noise):
            self.assertEqual(mass, tuple(exact.pop(counts)))
            self.assertEqual(belief[0], mass[0] / sum(mass))
        self.assertFalse(exact)

    def test_small_mismatched_audit(self):
        row = b.evaluate(3, self.noise)
        arms = row["arms"]
        self.assertEqual(arms["known"]["fee"], F(3, 64))
        self.assertEqual(arms["force"]["fee"], F(3, 32))
        self.assertEqual(arms["ignore"]["fee"], 0)
        self.assertEqual(arms["ignore"]["environmentMAP"]["mean"], F(1, 2))
        for env in ("H", "L", "mean"):
            gap = row["lossAssumePerfect"][env]
            self.assertEqual(gap["hit"], gap["fixed"] - gap["lost"])
            self.assertEqual(gap["net"], gap["hit"] - gap["inspectionCostDelta"])
            self.assertEqual(
                gap["net"],
                arms["known"]["future"][env]["gain"]
                - arms["assumePerfect"]["future"][env]["gain"],
            )
        self.assertGreaterEqual(row["lossAssumePerfect"]["mean"]["net"], 0)


if __name__ == "__main__":
    unittest.main()

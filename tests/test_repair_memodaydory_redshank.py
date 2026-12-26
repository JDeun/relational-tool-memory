import unittest
from fractions import Fraction

import rtm_repair_memodaydory_redshank as r
import torch


class BalancedReadout(unittest.TestCase):
    def test_count_excludes_agreement_probes(self):
        pairs = torch.tensor([[[1, 1], [-1, 1], [1, -1], [-1, -1]]], dtype=r.k.DT)
        source = torch.tensor([[1, -1, -1, -1]], dtype=r.k.DT)
        self.assertEqual(r.count_a(pairs, source).tolist(), [1])
        source[:, [0, 3]].neg_()
        self.assertEqual(r.count_a(pairs, source).tolist(), [1])

    def test_balanced_mass_with_missing_cells(self):
        w, info = r.balanced(torch.tensor([0, 0, 0, 4]))
        self.assertEqual(info["absent"], [1, 2, 3, 5])
        self.assertEqual(w.shape, (4, 2))
        torch.testing.assert_close(w[:3].sum(0), w[3])
        self.assertEqual(float(w.sum()), 8)
        with self.assertRaises(ValueError):
            r.balanced(torch.tensor([6]))

    def test_weighted_intercept_and_slope(self):
        # Two groups, weighted equally despite the first appearing twice.
        z = torch.tensor([[0.0, 0.0], [0.0, 0.0], [2.0, 2.0]], dtype=r.k.DT)
        w, _ = r.balanced(torch.tensor([0, 0, 1]))
        head = r.ridge(z[..., None], z, w)
        self.assertAlmostEqual(float(head.bias), 1 / 7)
        self.assertAlmostEqual(float(head.slope.item()), 6 / 7)
        with self.assertRaises(ValueError):
            r.ridge(z[..., None], z, w * 2)

    def test_equal_frequency_matches_standard_fit(self):
        z = torch.tensor([[[1, 2], [1, 4]], [[1, 1], [0, 1]]], dtype=r.k.DT)
        y = torch.tensor([[-1, 1], [1, -1]], dtype=r.k.DT)
        w, _ = r.balanced(torch.tensor([3, 5]))
        torch.testing.assert_close(r.ridge(z, y, w), r.u.fit(z, y))

    def test_training_only_frequencies_and_plain_validation(self):
        counts = torch.arange(6) % 3
        target = torch.tensor([[-1, 1]], dtype=r.k.DT).repeat(6, 1)
        zeros = torch.zeros((2, 6, 2, 1), dtype=r.k.DT)
        features = {h: zeros.clone() for h in r.k.SITES}
        features[2][1, :, :, 0] = target
        features[4][1, :, :, 0] = target
        votes, route, groups = r.choose(features, target, counts)
        self.assertEqual(route, [0, 2])
        self.assertEqual(votes.tolist(), [[6, 6, 6], [6, 12, 12]])
        for i in range(3):
            self.assertIn(i, groups[i]["absent"])
            self.assertEqual(sum(groups[i]["tools"]), 4)

    def test_count_improvement_requires_paired_gain(self):
        def run(before, after):
            case = {}
            scores = {}
            for arm, m in zip(r.ARMS, (before, after), strict=True):
                case[arm] = {"mismatch": {"channel": m}}
                acc = {q: str(1 - Fraction(m, 8)) for q in r.d.SIZES}
                scores[arm] = {
                    str(p): {key: acc.copy() for key in (*r.CONTROLS, "selected")}
                    for p in r.d.RATES
                }
            return case, scores

        runs = [run(2, 0), run(0, 0)]
        good = r.summarize(runs)
        self.assertTrue(good["balanced_improved"])
        self.assertFalse(good["balanced_strictly_above_controls_pooled"])
        self.assertEqual(good["change"]["3/4"]["pooled"], "1/8")
        runs[0][1]["balanced"]["7/8"]["selected"]["both"] = "3/4"
        self.assertFalse(r.summarize(runs)["balanced_improved"])

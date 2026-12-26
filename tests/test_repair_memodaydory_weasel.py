import unittest

import rtm_repair_memodaydory_weasel as w
import torch


def solve(gap, projection, coeff=(1, 1), level=0):
    def row(value):
        return torch.tensor([value], dtype=torch.float64)

    group = torch.full((1, 2, 4), float(level), dtype=torch.float64)
    return float(w.solve(group, row(coeff), row(gap), row(projection), 1)[0])


class WeaselTest(unittest.TestCase):
    def test_rivals_and_group_norm(self):
        value = solve([float("inf"), 10, 5], [(0, 0), (3, 4), (1, 1)])
        self.assertAlmostEqual(value, (10 - w.EPS) / 5, places=13)

    def test_original_rms_not_zero(self):
        # RMS(ones*sqrt(3)) with eps=1 equals 2, giving scale 2*2/(2+1).
        value = solve([2], [(1, 0)], (2, 1), 3**0.5)
        self.assertAlmostEqual(value, (2 - w.EPS) * 3 / 4, places=13)

    def test_ties_and_cap(self):
        self.assertEqual(solve([0], [(0, 0)]), 0)
        self.assertEqual(solve([w.EPS], [(1, 0)]), 0)
        self.assertEqual(solve([1], [(0, 0)]), 16)
        self.assertEqual(solve([20], [(0, 1)]), 16)
        self.assertEqual(solve([1, 2], [(0, 0), (0, 2)]), (2 - w.EPS) / 2)

    def test_spherical_bound(self):
        a = torch.tensor([3, 0, -1, 2, 2], dtype=torch.float64)
        b = torch.tensor([-4, 1, 2, 3, 2], dtype=torch.float64)
        actual = (a / a.norm() - b / b.norm()).norm()
        self.assertLessEqual(actual, 2 * (a - b).norm() / (a.norm() + b.norm()))

    def test_summary(self):
        a = torch.tensor([0, 2, 16, 9], dtype=torch.float64)
        b = torch.tensor([0, 1, 16, 10], dtype=torch.float64)
        report = w.compare(a, b)
        self.assertEqual(report["closed_larger"], 1)
        self.assertEqual(report["bisected_larger"], 1)
        self.assertEqual(report["closed"]["median"], 5.5)
        self.assertEqual(report["equal"], 2)

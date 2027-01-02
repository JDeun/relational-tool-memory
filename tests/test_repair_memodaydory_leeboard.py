"""Hand checks of odds transport and paired comparisons."""

import unittest

import rtm_repair_memodaydory_leeboard as l
import torch


def transport(rows, logits):
    joint = torch.tensor(rows, dtype=torch.float64)
    a = torch.tensor(logits, dtype=torch.float64)
    estimate = l.law.Estimate(-a, a, joint, l.law.independent(joint))
    return l.transport(estimate)


class TestLeeboard(unittest.TestCase):
    def test_symmetric_odds(self):
        result = transport(
            [[0.4, 0.1, 0.1, 0.4], [0.1, 0.4, 0.4, 0.1]], [[0, 0], [0, 0]]
        )
        self.assertEqual(result.product.tolist(), [[0.25] * 4] * 2)
        torch.testing.assert_close(
            result.joint,
            torch.tensor(
                [[0.4, 0.1, 0.1, 0.4], [0.1, 0.4, 0.4, 0.1]], dtype=torch.float64
            ),
        )

    def test_unequal_signals(self):
        row = transport([[0.4, 0.1, 0.1, 0.4]], [[1, -2]])
        a, b, c, d = row.joint[0]
        self.assertAlmostEqual(float(a * d / b / c), 16)
        self.assertAlmostEqual(float(c + d), float(row.soft.sigmoid()[0, 0]))
        self.assertAlmostEqual(float(b + d), float(row.soft.sigmoid()[0, 1]))
        self.assertGreater(d, row.product[0, -1])
        self.assertLess(d, 0.12)

    def test_independent_and_extreme(self):
        logs = [[0, 1], [2, -1], [-1000, 10], [1000, 1000]]
        row = transport([[0.12, 0.18, 0.28, 0.42]] * 4, logs)
        torch.testing.assert_close(row.joint, row.product)

    def test_invalid_zero(self):
        with self.assertRaises(ValueError):
            transport([[0.5, 0.5, 0, 0]], [[0, 0]])

    def test_gain_counts(self):
        y = torch.tensor([[1, -1], [1, 1], [-1, -1]])
        a = torch.tensor([[1, 1], [1, 1], [1, 1]])
        b = torch.tensor([[1, -1], [-1, 1], [1, -1]])
        change = l.paired(a, b, y)
        self.assertEqual(
            change["answers"], {"fixed": 2, "lost": 1, "both": 2, "neither": 1}
        )
        self.assertEqual(
            change["pairs"], {"fixed": 1, "lost": 1, "both": 0, "neither": 1}
        )


if __name__ == "__main__":
    unittest.main()

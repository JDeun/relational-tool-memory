import unittest

import rtm_repair_memodaydory_ketch as k
import torch


class KetchTest(unittest.TestCase):
    def test_marginals(self):
        x = k.laws(k.GRID).reshape(3, 2, 3)
        for d in (1, 2):
            margin = x.sum(d)
            torch.testing.assert_close(margin, margin[:1].expand_as(margin))
        torch.testing.assert_close(x.sum((1, 2)), k.GRID.new_ones(3))
        self.assertFalse(x[0].equal(x[2]))

    def test_sufficiency(self):
        probs = k.laws(k.GRID)
        torch.testing.assert_close(probs[1], (probs[0] + probs[2]) * 0.5)
        torch.testing.assert_close(
            k.posterior(torch.zeros((1, 6), dtype=k.g.DT)), k.GRID.new_zeros(1)
        )

    def test_counts(self):
        x = torch.tensor([[[[0, 1], [1, 1]], [[1, 1], [0, 0]], [[1, 1], [1, 1]]]])
        self.assertEqual(k.counts(x).tolist(), [[0, 1, 0, 1, 0, 1]])

    def test_complement(self):
        row = k.GRID.new_tensor([[2, 0, 0, 0, 0, 6]])
        self.assertAlmostEqual(
            float(
                k.posterior(row) + k.posterior(row.reshape(1, 2, 3).flip(2).flatten(1))
            ),
            0,
        )

    def test_constant(self):
        x = k.GRID.new_ones((1, 6))
        a, b = k.features(x)
        self.assertEqual(a.shape, (1, 8))
        self.assertEqual(b.tolist(), [[0.0, 0.0, 0.0, 1.0]])
        self.assertEqual(float(k.linear(x, k.GRID.new_zeros(6))[0]), 0)

    def test_signal(self):
        # E1 and E2 are observed, their conditional mean given their sum is half the sum.
        y = k.laws(k.GRID).reshape(-1, 2, 3)
        sign = (y[:, 1, 2] - y[:, 1, 0]) - (y[:, 0, 2] - y[:, 0, 0])
        torch.testing.assert_close(sign, 9 * k.GRID / 64)

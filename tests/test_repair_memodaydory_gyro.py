import unittest

import rtm_repair_memodaydory_gyro as y
import torch


class GyroTest(unittest.TestCase):
    def test_distribution(self):
        table = y.table(y.GRID)
        torch.testing.assert_close(table.sum(1), table.new_ones(45))
        torch.testing.assert_close(y.empirical(table), y.moments(y.GRID))
        torch.testing.assert_close(table[21:24], y.k.laws(y.k.GRID))

    def test_moments(self):
        log = torch.tensor([[[[0, 1], [1, 0]]], [[[1, 1], [0, 1]]]])
        self.assertEqual(
            y.empirical(y.k.counts(log)).tolist(), [[1, -1, -1, 1], [0, -1, 0, -1]]
        )

    def test_no_data(self):
        freq = torch.zeros(1, 6, dtype=torch.double)
        torch.testing.assert_close(y.posterior(freq)[0], y.moments(y.GRID).mean(0))

    def test_affine(self):
        x = torch.ones(4, 4, dtype=torch.double)
        self.assertTrue(torch.equal(y.apply(x, y.ridge(x, 3 * x)), 3 * x))

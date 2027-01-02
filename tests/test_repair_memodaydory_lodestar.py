import unittest

import rtm_repair_memodaydory_lodestar as l
import torch


class LodestarTest(unittest.TestCase):
    def test_witness(self):
        self.assertTrue(l.table(False)[:, 6].equal(l.table(False)[:, 10]))
        self.assertFalse(l.table(True)[:, 6].equal(l.table(True)[:, 10]))

    def test_no_polarity(self):
        draw = torch.tensor([[[[0.0, 0.1], [1.0, 0.9]]] * 4])
        h = torch.tensor([0.0])
        examples = l.couple(h, h + 0.25, draw)
        self.assertEqual(examples["copy"].tolist(), [[1] * 8])
        self.assertEqual(examples["single"].tolist(), [[1, 0] * 4])

    def test_equal_marginals(self):
        x = torch.tensor([[1, 0] * 4, [1, 1, 0, 0] * 2])
        self.assertTrue(l.features(x, False)[0].equal(l.features(x, False)[1]))
        self.assertEqual(l.features(x, True)[:, 2].tolist(), [1.0, 0.0])
        torch.testing.assert_close(l.risk(x, True), l.GRID.new_full((2,), 0.5))

    def test_bound(self):
        with self.assertRaises(ValueError):
            l.risk(torch.zeros((2, 8), dtype=torch.long), True, 1)

    def test_correlation(self):
        prob = l.table(True)
        mixed = (torch.arange(256) % 4 == 1) | (torch.arange(256) % 4 == 2)
        a = l.GRID[:, 0]
        torch.testing.assert_close(prob[mixed].sum(0), 2 * a * (1 - a))

    def test_kernels(self):
        raw = l.g.emission()
        opposite = raw.reshape(6, 3, 3).flip(2).flatten(1)
        torch.testing.assert_close(raw.sum(1), opposite.sum(1))
        self.assertEqual(raw[0, 0], opposite[0, 2])

"""PERIDOT hand checks for unit direction scaling and memory comparisons."""

import math
import unittest

import rtm_repair_memodaydory_peridot as p
import torch


class TestPeridot(unittest.TestCase):
    def setUp(self):
        self.query = torch.tensor([[[2.0, -1.0, 0.0]]], dtype=torch.float64)
        self.state = torch.tensor(
            [[[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]]], dtype=torch.float64
        )
        self.delta = torch.tensor([[[5.0, -1.0]]], dtype=torch.float64)

    def test_raw(self):
        expected = torch.tensor([[[-1.0, 0.0]]], dtype=torch.float64) / math.sqrt(3)
        torch.testing.assert_close(p.read(self.state, self.query), expected)

    def test_no_inplace(self):
        before = self.state.clone()
        other = p.temporary(self.state, self.query, self.delta)
        torch.testing.assert_close(self.state, before)
        torch.testing.assert_close(other[:, :, 2], before[:, :, 2])
        self.assertAlmostEqual(float(other[0, 0, 0, 0]), 1 + 2 * math.sqrt(3))

    def test_nonunit(self):
        other = p.temporary(self.state, self.query, self.delta)
        torch.testing.assert_close(
            p.read(other, self.query), p.read(self.state, self.query) + self.delta
        )

    def test_zero(self):
        with self.assertRaises(ArithmeticError):
            p.temporary(self.state, self.query * 0, self.delta)

    def test_per_layer(self):
        normal = p.cache.Cache(self.query, self.state)
        altered = p.cache.Cache(self.query + 1.0, self.state)
        cmp = p.compare([normal, altered, normal], [normal] * 3)
        self.assertEqual([k for k, v in cmp.items() if v["rows"]], ["tail2"])

    def test_nonfinite(self):
        with self.assertRaises(ArithmeticError):
            p.diff(self.query * float("inf"), self.query)

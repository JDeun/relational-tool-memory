import unittest

import rtm_repair_memodaydory_mizar as m
import torch


class Checks(unittest.TestCase):
    def test_no_rows(self):
        self.assertEqual(m.posterior(0, 0), 0.5)

    def test_extreme(self):
        self.assertEqual(m.posterior(100, 800), 1)
        self.assertEqual(m.posterior(100, 0), 0)
        with self.assertRaises(ValueError):
            m.posterior(1, 9)

    def test_variation(self):
        self.assertEqual(m.exact_score([3, 1, 0], [6, 5, 0]), 37)

    def test_aggregate(self):
        f = torch.zeros(256, dtype=torch.long)
        h = f.clone()
        f[3], f[1], f[2] = 2, 3, 1
        h[3], h[1], h[2] = 5, 4, 3
        d = m.summarize(f, h, (3,))
        self.assertEqual(d["counts"], [2, 4])
        self.assertEqual(d["hits"], [5, 7])

    def test_rank(self):
        approx = torch.tensor([1.0, 1.0, 1.0], dtype=torch.double)
        valid = torch.tensor([True, False, True])
        k = torch.tensor([[2], [2], [2]])
        h = torch.tensor([[1], [3], [2]])
        self.assertEqual(m.choose(approx, valid, k, h), (2, 1))

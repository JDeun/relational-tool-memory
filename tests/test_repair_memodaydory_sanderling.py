import unittest

import rtm_repair_memodaydory_sanderling as s
import torch


class Symmetry(unittest.TestCase):
    def test_keep_agreement(self):
        x = torch.tensor([[2.0, 3.0, 4.0, 5.0]])
        y = x.flip(1)
        out = s.contrast(x, y)
        self.assertEqual(out.tolist(), [[2.0, -1.0, 1.0, 5.0]])
        self.assertEqual(x.tolist(), [[2.0, 3.0, 4.0, 5.0]])

    def test_reverse(self):
        x = torch.tensor([[-3.0, 4.0, 2.0, 7.0]])
        y = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
        self.assertTrue(
            torch.equal(s.contrast(x, y)[:, 1:3], -s.contrast(y, x)[:, 1:3])
        )

    def test_tie(self):
        x = torch.tensor([[1.0, -3.0, 5.0, -1.0]])
        self.assertEqual(s.k.u.labels(s.contrast(x, x)).tolist(), [[1, 1, 1, -1]])

    def test_gap(self):
        x = torch.tensor([[1.0, -3.0, 5.0, -1.0]])
        self.assertEqual(
            s.signed_gap(x, torch.tensor([[1, 1, 1, 1]])).tolist(), [-3.0, 5.0]
        )

    def test_wrong_shape(self):
        with self.assertRaises(ValueError):
            s.contrast(torch.zeros(2, 4), torch.zeros(1, 4))

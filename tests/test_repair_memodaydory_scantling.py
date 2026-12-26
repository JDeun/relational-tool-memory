import unittest

import rtm_repair_memodaydory_scantling as s
import torch


class TestScantling(unittest.TestCase):
    def test_support(self):
        tables = torch.tensor(
            [s.cw.br.XOR, s.cw.br.A, s.cw.br.B, s.cw.br.OR, (0, 0, 1, 0), (0, 1, 0, 0)]
        )
        self.assertEqual(
            s.unary(tables).tolist(), [False, True, True, False, False, False]
        )

    def test_factorial(self):
        first = s.source(2244, 0)
        revised = s.source(2244, 0, change=(False, True))
        self.assertEqual(len(first.truth.flatten(1).unique(dim=0)), 8)
        self.assertTrue(torch.equal(s.cw.infer(first.measured), first.truth))
        self.assertEqual(first.original, revised.original)
        self.assertTrue(torch.equal(first.truth[:, 0], revised.truth[:, 0]))
        self.assertTrue(torch.equal(first.truth[:, 1, -1], -revised.truth[:, 1, -1]))

    def test_interaction(self):
        x = torch.tensor([[1.0, 0.0, -2.0, 4.0]])
        cue = torch.arange(24).reshape(1, 3, 8)
        v = s.features(x, cue, "interaction")
        self.assertEqual(v.shape, (1, 101))
        self.assertTrue(torch.equal(v[:, :5], s.features(x, cue, "signed")))
        self.assertEqual(v[0, -1], 92.0)

    def test_batch_unary(self):
        truth = torch.tensor([s.cw.br.A, s.cw.br.B], dtype=torch.float64) * 2 - 1
        x = torch.tensor([[0.1, 0.2, 0.3, 0.4]], dtype=torch.float64).expand(2, -1)
        torch.testing.assert_close(s.direct(x, truth), x.new_tensor([0.4, 0.2]))

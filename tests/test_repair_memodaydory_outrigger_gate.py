"""Hand checks for OUTRIGGER source selection. No model or panel needed."""

import math
import unittest

import rtm_repair_memodaydory_outrigger_gate as gate
import torch


def _double(values):
    return torch.tensor(values, dtype=torch.float64)


class OutriggerGateTest(unittest.TestCase):
    def test_queries_do_not_share_choices(self):
        x = torch.zeros((2, 8, 8), dtype=torch.float64)
        x[:, 2, 0] = 4
        x[:, 4, 0] = -2
        g = _double([0.5, -1])
        result = gate.select(x, g, torch.tensor([[0, 1], [1, 0]]))
        self.assertEqual(result.shape, (2, 2, 8))
        torch.testing.assert_close(result[:, :, 0], _double([[2.5, -0.5], [4, -2]]))
        other = gate.select(x, g, torch.tensor([[1, 1], [0, 0]]))
        self.assertTrue(torch.equal(other[:, 0], result[:, 1]))
        self.assertTrue(torch.equal(other[:, 1], result[:, 1]))

    def test_affine_offsets_and_strict_positive_gate(self):
        x = torch.zeros((2, 8, 8), dtype=torch.float64)
        x[:, 2, 0], x[:, 4, 0], x[:, 6, 0] = 4, -2, 3
        x[0, 1, 0], x[0, 3, 0] = 2, 1
        params = x.new_zeros((2, 89))
        params[:, 0] = math.atanh(0.5)
        # a(e) = 2 + 3e, b(e) = 5 - e, hence response 11 + 2v.
        params[:, 8:10] = _double([2, 5])
        params[:, 17:19] = _double([3, -1])
        g, soft, hard = gate._read(gate._features(x), params)
        torch.testing.assert_close(g, _double([0.5, 0]))
        torch.testing.assert_close(soft, _double([[16, 10], [13, 13]]))
        torch.testing.assert_close(hard, _double([[19, 7], [7, 19]]))

    @torch.inference_mode()
    def test_crossfit_inside_inference(self):
        # Identical held-out features. Reverse all labels on one nonadjacent
        # group and require that only the other fits see the change.
        x = torch.zeros((5, 8, 8), dtype=torch.float64)
        x[:, 2, 0] = 1
        x[:, 4, 0] = 1
        tools = torch.tensor([9, 3, 9, 3])
        labels = _double([[1, 1], [1, 1], [1, 1], [1, 1]])
        first = gate.fit(x, labels, tools)
        labels[[0, 2]] = -1
        second = gate.fit(x, labels, tools)
        for p, q in zip(first, second, strict=True):
            self.assertTrue(torch.equal(p[[0, 2]], q[[0, 2]]))
            self.assertEqual(q.dtype, torch.float64)
            self.assertFalse(q.requires_grad)
        self.assertTrue((second[1][[1, 3]] < 0).all())
        self.assertTrue((first[1][-1] > 0).all())
        torch.testing.assert_close(second[1][-1], _double([0, 0]))

    def test_reversing_both_markers_and_values(self):
        x = torch.zeros((6, 8, 8), dtype=torch.float64)
        x[:, 1, 0] = _double([1, 1, 1, 1, 1, -1])
        x[:, 2, 0] = _double([1, -1, 1, -1, 1, -1])
        x[:, 4, 0] = _double([1, -1, -1, 1, -1, 1])
        labels = _double([[1, 1], [-1, -1], [1, -1], [-1, 1]])
        g, soft, hard = gate.fit(x, labels, torch.tensor([2, 2, 7, 7]))
        self.assertGreater(float(g[4]), 0)
        self.assertAlmostEqual(float(g[4]), -float(g[5]))
        for result in (soft, hard):
            self.assertTrue(torch.equal(result[4], result[5]))
            self.assertTrue(torch.equal(result[4].sign(), labels[2]))

    def test_cannot_crossfit_one_tool(self):
        x = torch.zeros((2, 8, 8), dtype=torch.float64)
        with self.assertRaises(ValueError):
            gate.fit(x, _double([[1, -1]]), torch.tensor([0]))

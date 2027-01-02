"""Two orthogonal scalar updates and an untouched nonlinear column."""

import unittest

import rtm_repair_memodaydory_caracara as c
import torch


class Hand(unittest.TestCase):
    def test_two_steps(self):
        k = torch.eye(2, dtype=torch.float64)[None]
        q = k.flip(1)
        v = k * 2
        beta = k.new_full((1, 2), 0.5)
        r = k.new_tensor([0.25])
        t = k.new_tensor(1.0)
        for _ in range(2):
            t = t + t.tanh() / 4
        expected = torch.zeros_like(k)
        expected[0, 1, 0] = t
        out, ranks = c.dense(k, q, v, beta, r)
        self.assertEqual([int(ranks[j].item()) for j in range(2)], [1, 2])
        torch.testing.assert_close(out, expected)
        torch.testing.assert_close(c.columns(k, q, v, beta, r), expected)
        expected[0, 1, 0] = 1
        torch.testing.assert_close(c.backward_linear(k, q, v, beta), expected)

    def test_counts(self):
        a, b = c.cost(2, 1), c.cost(2, 2)
        self.assertEqual(a["state_entries"], 4)
        self.assertEqual(b["state_entries"], 2)
        self.assertEqual(b["key_scalar_reads"], 2 * a["key_scalar_reads"])
        for key in ("value_scalar_reads", "length_d_dots", "tanh"):
            self.assertEqual(a[key], b[key])

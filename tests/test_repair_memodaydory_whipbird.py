"""Tiny deterministic examples for an adaptive change in direction."""

import unittest

import rtm_repair_memodaydory_whipbird as w
import torch


class Hand(unittest.TestCase):
    def test_both_sides(self):
        k = torch.tensor([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=torch.float64)
        v = k.new_tensor([[[2, 4, 8], [2, 4, 8]]])
        inputs = k, k, v, k.new_full((1, 2), 0.5), k.new_zeros(1)
        # First state row becomes [2,4,4.5]. Next pre-mix row is
        # [2,4,6.25], so column zero receives 4/2 or 6.25/2.
        right = w.sweep(inputs, 0, (1, 1))
        left = w.sweep(inputs, 0, (1, -1))
        torch.testing.assert_close(right, k.new_tensor([[2, 4]]))
        torch.testing.assert_close(left, k.new_tensor([[2, 5.125]]))

    def test_request_and_edits(self):
        k = torch.zeros(2, 4, 5, dtype=torch.float64)
        k[:, :, 0] = 1
        v = torch.zeros_like(k)
        v[1, :, 0] = -2
        v[:, 3, 4] = 4
        inputs = k, k, v, k.new_full((2, 4), 0.5), k.new_tensor([0.25, -0.25])
        asks = []
        probe = w.oracle(torch.tensor([[1, -1], [1, -1]]))

        def ask(action):
            asks.append(action)
            return probe(action)

        for fn in (w.dense, w.direct):
            action, reply, reads = w.edited(fn, inputs, ask)
            self.assertEqual(action.tolist(), [1, 0])
            self.assertEqual(reply.tolist(), [-1, 1])
            self.assertGreater(float(reads[0, 0, -1, 0]), 0)
            self.assertEqual(float(reads[1, 0, -1, 0]), 0)
        self.assertEqual(len(asks), 2)

    def test_work(self):
        stats = w.cost(5, 4)["direct"]
        self.assertEqual(stats["column_updates"], (4 + 3 + 2) + 5 * (5 + 4 + 3 + 2))
        self.assertEqual(stats["record_revisits"], 3 + 4 * 4)

import unittest
from types import SimpleNamespace

import rtm_repair_memodaydory_yellowlegs as y
import torch


def tensor(x):
    return torch.tensor(x, dtype=torch.float64)


class Hand(unittest.TestCase):
    def test_decay_before_writes(self):
        matrix = tensor([[[[8.0]]]])
        read = y.pullback(
            matrix,
            tensor([[[1.0]]]),
            tensor([[[[1.0]]]]),
            tensor([[[[4.0]]]]),
            tensor([[[0.5]]]),
            tensor([[0.25]]),
        )
        self.assertEqual(read.item(), 3.0)
        self.assertEqual(matrix.item(), 8.0)

    def test_noncommuting(self):
        matrix = tensor([[[[2.0]]]])
        keys = tensor([[[[1.0]], [[1.0]], [[1.0]]]])
        args = (
            matrix,
            tensor([[[1.0]]]),
            keys,
            tensor([[[[4.0]], [[6.0]], [[8.0]]]]),
            tensor([[[0.5], [0.5], [0.5]]]),
            tensor([[1.0]]),
        )
        self.assertEqual(y.pullback(*args).item(), 6.25)
        self.assertEqual(y.pullback(*args, reverse=False).item(), 4.75)

    def test_gate(self):
        first = tensor([[1.0, -1.0]])
        self.assertTrue(torch.equal(y.write(first, first), first))
        changed = y.write(first, -first)
        self.assertLess(changed[0, 0], -1)
        self.assertLess(changed[0, 1], 1)

    def test_ledger(self):
        state = SimpleNamespace(
            matrix=torch.zeros(2, 4, 3, 2), history=torch.zeros(2, 2, 48)
        )
        counts = y.ledger(state, 16)
        self.assertEqual(counts["commonState"], 120)
        self.assertEqual(counts["adjointVectors"], 20)
        self.assertEqual(counts["sharedOneRow"], [16, 17, 17])

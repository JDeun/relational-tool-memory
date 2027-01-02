"""GRAPHITE hand checks for token choice, divergence and stored differences."""

import unittest

import rtm_repair_memodaydory_graphite as p
import torch


def mock(hidden, state, tail):
    saved = p.g.cache.Cache(tail, state)
    clean = p.g.cache.Cache(torch.zeros_like(tail), torch.zeros_like(state))
    return p.g.Result(hidden, (clean, saved, saved), {})


class TestGraphite(unittest.TestCase):
    def test_tied_maximum(self):
        vocab = torch.tensor([[1, 0], [0, 2], [0, 2]])
        rows = torch.tensor([[0, 1], [1, -2], [2, 1]])
        self.assertEqual(p.choose(rows, vocab).tolist(), [1, 0, 0])

    def test_nonfinite(self):
        with self.assertRaises(ArithmeticError):
            p.choose(torch.tensor([[float("nan")]]), torch.ones(1, 1))

    def test_reconvergence(self):
        rows = torch.tensor([[1, 0, 2], [0, 1, 0], [0, 0, 0], [0, 0, 3]])
        diff = p.divergence(rows, torch.zeros_like(rows))
        self.assertEqual(diff["first"], [1, 1, 1])
        self.assertEqual(diff["never"], 1)
        self.assertEqual(diff["different"], [1, 1, 2])

    def test_identical(self):
        rows = torch.zeros(5, 3, dtype=torch.long)
        self.assertEqual(p.divergence(rows, rows)["first"], [0, 0, 0])

    def test_stored_error_counts_rows_once(self):
        z = torch.zeros(2, 1)
        changed = mock(z, z + 3, torch.tensor([[1.0], [0.0]]))
        ref = mock(z, z, z)
        self.assertEqual(p.memory_error(changed, ref, "state").tolist(), [3.0, 3.0])
        self.assertEqual(p.memory_error(changed, ref, "tail").tolist(), [1.0, 0.0])

    def test_unexpected_only_before_divergence(self):
        ids = torch.tensor([[0, 0, 0], [2, 0, 0]])
        z = torch.zeros(2, 1)
        base = mock(z, z, z)
        changed = mock(z + 1, z, z)
        report = p.compare((ids, [changed] * 4), (ids * 0, [base] * 4))
        self.assertEqual([r["unexpected"] for r in report["steps"]], [0, 1, 1, 1])

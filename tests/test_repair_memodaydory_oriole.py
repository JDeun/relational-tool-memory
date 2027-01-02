import unittest
from types import SimpleNamespace
from unittest.mock import patch

import rtm_repair_memodaydory_oriole as o
import torch


class OrioleTest(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[[[1.0, 0.101]]], [[[2.0, 0.201]]]], dtype=torch.double)
        self.s = torch.tensor([-1, 1])

    def test_exact_restoration(self):
        x, aux, cost = o.encode(self.x, 1, self.s, "FP64", "keep")
        self.assertEqual(cost["changes"], 2)
        self.assertEqual(aux.untyped_storage().nbytes(), 16)
        self.assertTrue(torch.equal(o.restore(x, 1, aux), self.x))
        self.assertTrue(torch.equal(o.t.sign(x.flatten(1)[:, 1]), self.s))

    def test_quantized_state_only_changes_one_value(self):
        for mode in ("FP32", "BF16"):
            x, aux, _ = o.encode(self.x, 1, self.s, mode, "keep")
            self.assertEqual(aux.dtype, o.DTYPES[mode])
            value = o.restore(x, 1, aux).flatten(1)
            self.assertTrue(torch.equal(value[:, 0], self.x.flatten(1)[:, 0]))
            self.assertTrue(
                torch.equal(value[:, 1], self.x.flatten(1)[:, 1].to(aux.dtype).double())
            )

    def test_removed_and_zero_storage_are_different_controls(self):
        x, saved, _ = o.encode(self.x, 1, self.s, "FP64", "remove")
        self.assertEqual(int(x.flatten(1)[:, 1].count_nonzero()), 0)
        self.assertTrue(torch.equal(o.restore(x, 1, saved), self.x))
        y, saved, _ = o.encode(self.x, 1, self.s, "zero", "keep")
        self.assertIsNone(saved)
        self.assertTrue(torch.equal(o.restore(y, 1, saved), x))

    def test_tolerance_counts_union_of_failed_rows(self):
        f = o.Frame(self.s, {"a": self.x, "b": self.x}, {})
        other = o.Frame(self.s, {"a": self.x + 2e-10, "b": self.x + 3e-10}, {})
        metrics = o.distances(f, other)
        self.assertEqual(metrics["any_failed"], 2)
        self.assertEqual(metrics["a_failed"], 2)
        self.assertEqual(metrics["b_failed"], 2)

    def test_restoration_precedes_update(self):
        def advance(stack, prev, x):
            updated = tuple(
                c._replace(state=c.state + x.reshape(-1, 1, 1, 1)) for c in prev
            )
            return updated, updated[0].state.flatten(1)

        embed = torch.tensor([[0.2], [-0.5], [0.5], [0.77]], dtype=torch.double)
        ids = torch.tensor([[0, 1, 3, 3, 3], [0, 2, 3, 3, 3]])
        net = SimpleNamespace(w={"model.embed_tokens.weight": embed})
        cache = o.k.g.cache.Cache(torch.zeros(1, 1, 1), self.x[:1])
        stack = SimpleNamespace(
            ctx=SimpleNamespace(net=net), prev=(cache, cache, cache)
        )
        head = torch.ones(1, dtype=torch.double)
        with patch.object(o, "step", advance):
            rows = [
                dict(o.stream(stack, ids, head, 1, mode, v))[3]
                for mode, v in (
                    ("none", "keep"),
                    ("FP64", "keep"),
                    ("FP64", "reverse"),
                    ("zero", "keep"),
                )
            ]
        reference, keep, reverse, zero = rows
        self.assertTrue(torch.equal(keep.prediction, self.s))
        self.assertTrue(torch.equal(reverse.prediction, -self.s))
        self.assertEqual(keep.cost["writes"], 8)
        self.assertEqual(keep.cost["restores"], 6)
        self.assertEqual(o.distances(keep, reference)["any_failed"], 0)
        self.assertEqual(o.distances(reverse, reference)["any_failed"], 0)
        self.assertEqual(o.distances(zero, reference)["hidden_failed"], 2)

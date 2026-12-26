import unittest
from types import SimpleNamespace
from unittest.mock import patch

import rtm_repair_memodaydory_otter as o
import torch


def cache(n):
    return o.l.g.cache.Cache(
        torch.zeros(n, 1, 1, dtype=torch.float64),
        torch.zeros(n, 1, 2, 1, dtype=torch.float64),
    )


class BranchRestore(unittest.TestCase):
    def test_left_transport(self):
        original = (cache(1), cache(1), cache(1))
        original[-1].state.fill_(7)
        transform = torch.tensor([[[[1, 3], [0, 2]]]], dtype=torch.float64)
        delta = torch.tensor([[[[2], [4]]]], dtype=torch.float64)
        result = o.restore(original, transform, delta)
        self.assertEqual(result[-1].state.flatten().tolist(), [21, 15])
        self.assertEqual(original[-1].state.flatten().tolist(), [7, 7])
        self.assertTrue(torch.equal(result[1].state, original[1].state))

    def test_last_split_and_no_split(self):
        # Row 0 stays on the old token path. Row 1 changes the penultimate
        # decision. Row 2 changes the last decision with no subsequent input.
        base = SimpleNamespace(
            choices=torch.zeros(3, 20, dtype=torch.long),
            caches=[(cache(3), cache(3), cache(3)) for _ in range(20)],
        )
        maps = [
            (torch.eye(2, dtype=torch.float64) * j).expand(3, 1, 2, 2)
            for j in range(4, 20)
        ]
        delta = torch.ones(3, 1, 2, 1, dtype=torch.float64)

        def step(stack, prev, word, site, effect, direct):
            self.assertEqual(word.tolist(), [1])
            self.assertEqual(prev[-1].state.flatten().tolist(), [18, 18])
            self.assertIsNone(effect)
            self.assertTrue(direct)
            last = prev[-1]._replace(state=prev[-1].state + 2)
            return (*prev[:-1], last), SimpleNamespace(hidden=torch.tensor([[0, 1]]))

        with (
            patch.object(o.l, "step", side_effect=step),
            patch.object(o.l, "logits", side_effect=lambda s, h: h),
        ):
            result, calls = o.resume(
                None,
                base,
                maps,
                torch.tensor([20, 18, 19]),
                torch.tensor([0, 1, 1]),
                delta,
                True,
            )
        self.assertEqual(calls, 1)
        self.assertEqual(result.tokens[:, -2:].tolist(), [[0, 0], [1, 1], [0, 1]])
        self.assertEqual(result.final[-1].state[:, 0, 0, 0].tolist(), [19, 20, 19])
        self.assertFalse(base.caches[-1][-1].state.any())
        report = o.compare(o.output(base), result, strict=False)
        self.assertEqual(report["token_errors"], 3)
        self.assertEqual(report["cache_error_with_equal_tokens"], 1)
        with self.assertRaises(ArithmeticError):
            o.compare(o.output(base), result)

    def test_tail_matters_even_with_equal_tokens(self):
        left = o.Output(torch.tensor([[1]]), (cache(1), cache(1), cache(1)))
        right = o.Output(left.tokens, (cache(1), cache(1), cache(1)))
        right.final[0].tail.fill_(1)
        with self.assertRaises(ArithmeticError):
            o.compare(left, right)

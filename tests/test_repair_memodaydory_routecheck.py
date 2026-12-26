"""Synthetic probability and masking checks for explicit attention routing."""

import math
import unittest

import torch
from rtm_repair_memodaydory_routecheck import reference


def _basis(dtype=torch.float64):
    # Identity values expose each individual token probability in the read.
    q = torch.zeros((1, 1, 7, 7), dtype=dtype)
    k = torch.zeros_like(q)
    q[0, 0, 6, 0] = math.sqrt(7)
    k[0, 0, :, 0] = torch.arange(1, 8, dtype=dtype).log()
    v = torch.eye(7, dtype=dtype)[None, None]
    return q, k, v, torch.tensor([[[3, 5], [1, 2]]]), torch.tensor([6])


class RouteCheck(unittest.TestCase):
    def test_probabilities_local_ratios_and_outside_tokens(self):
        expected = {
            "unchanged": [1, 2, 3, 4, 5, 6, 7],
            "target": [1, 0, 0, 16 / 3, 20 / 3, 8, 7],
            "other": [1, 8, 12, 0, 0, 0, 7],
            "balanced": [1, 4, 6, 8 / 3, 10 / 3, 4, 7],
        }
        for dtype in (torch.float32, torch.float64):
            for policy, weights in expected.items():
                original, changed, mass = reference(*_basis(dtype), policy)
                torch.testing.assert_close(
                    mass[0, 0], torch.tensor([15, 5], dtype=dtype) / 28
                )
                torch.testing.assert_close(
                    original[0, 0], torch.arange(1, 8, dtype=dtype) / 28
                )
                torch.testing.assert_close(
                    changed[0, 0], torch.tensor(weights, dtype=dtype) / 28
                )
                self.assertTrue(
                    torch.equal(changed[..., [0, 6]], original[..., [0, 6]])
                )
                if policy == "unchanged":
                    self.assertTrue(torch.equal(changed, original))

    def test_grouped_query_heads_and_right_padding(self):
        q = torch.full((2, 4, 5, 1), 15.0, dtype=torch.float64)
        k = torch.full((2, 2, 5, 1), 1000.0, dtype=q.dtype)
        v = torch.full_like(k, 12345)
        spans = torch.tensor([[[0, 0], [1, 1]], [[1, 1], [0, 0]]])
        last = torch.tensor([2, 3])
        for row, end in enumerate(last.tolist()):
            q[row, :, end, 0] = torch.arange(4, dtype=q.dtype) * math.log(2)
            k[row, :, : end + 1] = 0
            k[row, :, 0] = 1
            v[row, :, : end + 1] = 0
            v[row, 0, 0] = 1
            v[row, 1, 0] = 10
            v[row, :, end] = 2
        original, changed, mass = reference(q, k, v, spans, last, "target")
        self.assertEqual(original.shape, (2, 4, 1))
        self.assertEqual(changed.shape, (2, 4, 1))
        self.assertEqual(mass.shape, (2, 4, 2))
        for head, factor in enumerate((1, 1, 10, 10)):
            w = 2**head
            for row, end in enumerate(last.tolist()):
                denom = w + end
                before = (w * factor + 2) / denom
                after = ((w + 1) * factor + 2 if row == 0 else 2) / denom
                self.assertAlmostEqual(float(original[row, head, 0]), before)
                self.assertAlmostEqual(float(changed[row, head, 0]), after)
                self.assertAlmostEqual(float(mass[row, head, row]), w / denom)
                self.assertAlmostEqual(float(mass[row, head, 1 - row]), 1 / denom)

    def test_global_underflow_preserves_local_ratios(self):
        q = torch.ones((1, 1, 4, 1), dtype=torch.float64)
        k = torch.tensor([-2000, -2000 + math.log(3), 0, 0], dtype=q.dtype).reshape_as(
            q
        )
        v = torch.tensor([2, 6, 10, 0], dtype=q.dtype).reshape_as(q)
        spans = torch.tensor([[[0, 1], [2, 2]]])
        last = torch.tensor([3])
        original, changed, mass = reference(q, k, v, spans, last, "target")
        self.assertEqual(mass.tolist(), [[[0.0, 0.5]]])
        self.assertEqual(original.item(), 5)
        self.assertAlmostEqual(changed.item(), 2.5, places=12)
        k[..., -1, :] = 2000
        original, changed, mass = reference(q, k, v, spans, last, "balanced")
        self.assertEqual(mass.sum().item(), 0)
        self.assertTrue(torch.equal(original, changed))

    def test_invalid_intervals_shapes_and_values(self):
        q, k, v, spans, last = _basis()
        for ranges in (
            [[0, 2], [2, 4]],
            [[0, 1], [3, 6]],
            [[4, 3], [1, 1]],
            [[-1, 0], [1, 1]],
        ):
            with self.assertRaises(ValueError):
                reference(q, k, v, torch.tensor([ranges]), last, "other")
        for index, bad in (
            (0, q.float()),
            (1, k[..., :-1]),
            (2, v * math.nan),
            (3, spans.float()),
            (4, last + 1),
            (5, "invalid"),
        ):
            args = [q, k, v, spans, last, "target"]
            args[index] = bad
            with self.assertRaises(ValueError):
                reference(*args)
        with self.assertRaises(ValueError):
            reference(
                q,
                k.expand(-1, 2, -1, -1),
                v.expand(-1, 2, -1, -1),
                spans,
                last,
                "target",
            )
        with self.assertRaises(ValueError):
            reference(q * 1e300, k * 1e300, v, spans, last, "balanced")

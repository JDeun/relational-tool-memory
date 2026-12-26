"""Synthetic field-level attention transport and whole-report counterexample."""

import unittest
from math import log, sqrt

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from rtm_repair_memodaydory_field import transport
    from rtm_repair_memodaydory_route import redistribute


def tensors(dtype):
    rng = torch.Generator().manual_seed(731)
    q, k, v = (torch.randn(2, n, 15, 5, generator=rng, dtype=dtype) for n in (6, 2, 2))
    spans = torch.tensor(
        [
            [[[0, 1], [6, 6]], [[3, 3], [7, 8]], [[4, 4], [9, 10]]],
            [[[8, 9], [1, 2]], [[10, 10], [3, 3]], [[11, 11], [5, 6]]],
        ]
    )
    last = torch.tensor([11, 13])
    alpha = torch.tensor([[0, 0.25, 1], [0.6, 0.5, 0.1]], dtype=dtype)
    return q, k, v, spans, last, alpha


def full_weights(q, k, v, spans, last, alpha):
    """Rebuild the complete causal probability row, one head at a time."""
    batch, heads, _, width = q.shape
    out = q.new_empty(batch, heads, width)
    mass = q.new_empty(batch, heads, alpha.size(1), 2)
    for b, end in enumerate(last.tolist()):
        for h in range(heads):
            group = h // (heads // k.size(1))
            keys = k[b, group, : end + 1]
            values = v[b, group, : end + 1]
            logits = (keys @ q[b, h, end]) / sqrt(width)
            original = logits.softmax(0)
            edited = original.clone()
            for f, field in enumerate(spans[b].tolist()):
                slots = [slice(i, j + 1) for i, j in field]
                for i, slot in enumerate(slots):
                    mass[b, h, f, i] = original[slot].sum()
                total = mass[b, h, f].sum()
                for slot, weight in zip(
                    slots, [alpha[b, f], 1 - alpha[b, f]], strict=True
                ):
                    edited[slot] = total * weight * logits[slot].softmax(0)
            torch.testing.assert_close(edited.sum(), original.sum())
            out[b, h] = edited @ values - original @ values
    return out, mass


@unittest.skipIf(torch is None, "PyTorch unavailable")
class Field(unittest.TestCase):
    def test_grouped_heads_and_mixed_trust(self):
        for dtype, eps in ((torch.float64, 1e-10), (torch.float32, 1e-5)):
            args = tensors(dtype)
            before = tuple(a.clone() for a in args)
            expected = full_weights(*args)
            got = transport(*args)
            self.assertEqual(got[0].shape, (2, 6, 5))
            self.assertEqual(got[1].shape, (2, 6, 3, 2))
            torch.testing.assert_close(got, expected, rtol=0, atol=eps)
            torch.testing.assert_close(args, before, rtol=0, atol=0)

    def test_single_field_agrees_with_original_policies(self):
        q, k, v, s, last, alpha = tensors(torch.float64)
        for policy, weight in (("target", 1), ("other", 0), ("balanced", 0.5)):
            for j in range(3):
                spans = s[:, j : j + 1]
                got, prob = transport(
                    q, k, v, spans, last, torch.full_like(alpha[:, :1], weight)
                )
                expected, mass = redistribute(q, k, v, spans[:, 0], last, policy)
                torch.testing.assert_close(got, expected, rtol=0, atol=1e-10)
                torch.testing.assert_close(prob, mass.unsqueeze(2), rtol=0, atol=1e-10)

    def test_reordering_and_source_exchange(self):
        q, k, v, s, last, alpha = tensors(torch.float64)
        out, mass = transport(q, k, v, s, last, alpha)
        perm = [2, 0, 1]
        got, prob = transport(q, k, v, s[:, perm], last, alpha[:, perm])
        torch.testing.assert_close(got, out)
        torch.testing.assert_close(prob, mass[:, :, perm])
        got, prob = transport(q, k, v, s.flip(2), last, 1 - alpha)
        torch.testing.assert_close(got, out)
        torch.testing.assert_close(prob, mass.flip(-1))

    def test_no_effect_from_future_tokens_or_unrelated_queries(self):
        args = tensors(torch.float64)
        expected = transport(*args)
        q, k, v, _, last, _ = args
        for b, end in enumerate(last.tolist()):
            q[b, :, :end] = 100
            for x in (q, k, v):
                x[b, :, end + 1 :] = 1000
        torch.testing.assert_close(transport(*args), expected, atol=0, rtol=0)

    def test_underflow_still_preserves_conditional_weights(self):
        q = torch.ones(1, 1, 5, 1, dtype=torch.float64)
        k = torch.tensor([-2000, -2000, 0, 0, 0], dtype=q.dtype).view_as(q)
        v = torch.tensor([2, 4, 0, 0, 0], dtype=q.dtype).view_as(q)
        args = (
            q,
            k,
            v,
            torch.tensor([[[[0, 1], [2, 3]]]]),
            torch.tensor([4]),
            q.new_ones(1, 1),
        )
        got, mass = transport(*args)
        self.assertEqual(mass[..., 0].item(), 0)
        self.assertAlmostEqual(got.item(), 2)

    def test_equal_values_per_field_but_whole_report_changes(self):
        # Reports share both values. Their attention weights are 1:3 and 3:1.
        q = torch.ones(1, 1, 5, 1, dtype=torch.float64)
        k = torch.tensor([0, log(3), log(3), 0, 0], dtype=q.dtype).view_as(q)
        v = torch.tensor([0, 1, 0, 1, 0], dtype=q.dtype).view_as(q)
        last = torch.tensor([4])
        fields = torch.tensor([[[[0, 0], [2, 2]], [[1, 1], [3, 3]]]])
        reports = torch.tensor([[[0, 1], [2, 3]]])
        fine, _ = transport(q, k, v, fields, last, q.new_ones(1, 2))
        whole, _ = redistribute(q, k, v, reports, last, "target")
        self.assertEqual(fine.item(), 0)
        self.assertAlmostEqual(whole.item(), 2 / 9)

    def test_malformed_shapes_and_values(self):
        args = tensors(torch.float64)
        q, k, v, s, last, alpha = args
        for i, bad in (
            (0, q[:, :5]),
            (1, k[:, :, :-1]),
            (2, v.float()),
            (3, s.int()),
            (3, s[..., 0]),
            (4, last[:, None]),
            (4, last.int()),
            (4, torch.tensor([11, 15])),
            (5, alpha.float()),
            (5, alpha.to("meta")),
            (5, alpha[:, :2]),
            (5, alpha - 0.1),
            (5, alpha + 0.1),
        ):
            with self.subTest(i=i, shape=bad.shape), self.assertRaises(ValueError):
                transport(*args[:i], bad, *args[i + 1 :])
        for i in (0, 1, 2, 5):
            bad = args[i].clone()
            bad.flatten()[0] = float("nan")
            with self.subTest(i=i), self.assertRaises(ValueError):
                transport(*args[:i], bad, *args[i + 1 :])
        for span in ([-1, 1], [3, 2], [1, 2], [6, 6], [8, 8], [10, 11]):
            bad = s.clone()
            bad[0, 1, 0] = torch.tensor(span)
            with self.subTest(span=span), self.assertRaises(ValueError):
                transport(q, k, v, bad, last, alpha)
        with self.assertRaises(ValueError):
            transport(q, k, v, s[:, :0], last, alpha[:, :0])
        with self.assertRaises(ValueError):
            transport(q.half(), k.half(), v.half(), s, last, alpha.half())

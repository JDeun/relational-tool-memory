"""Independent rank-one steering checks on a synthetic frozen decoder."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    import rtm_repair_memodaycontext_layer as schedule
    import rtm_repair_memodayrank_layer as layer


class Tail:
    width = 12

    def __init__(self, generator):
        self.head = torch.nn.Parameter(
            torch.randn(8, self.width, generator=generator), requires_grad=False
        )

    def replay(self, h, skip, aux):
        return skip + h.tanh() * (aux + 1)

    def project(self, final):
        return final @ self.head.T

    def features(self, generator, scale):
        h = torch.randn(128, self.width, generator=generator) * scale
        skip = torch.randn(128, self.width, generator=generator)
        aux = torch.randn(128, 1, generator=generator)
        final = self.replay(h, skip, aux)
        return {
            "h": h,
            "skip": skip,
            "aux": aux,
            "final": final,
            "logits": self.project(final),
        }


@unittest.skipIf(torch is None, "Requires PyTorch")
class TestDayRankLayer(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.enterContext(patch.object(schedule, "STEPS", 3))
        self.enterContext(patch.object(schedule, "BATCH", 16))
        g = torch.Generator().manual_seed(8570)
        self.tail = Tail(g)
        self.a = self.tail.features(g, 0.3)
        self.b = self.tail.features(g, 1.7)
        self.weights = torch.randn(2, self.tail.width, generator=g)
        self.signs = torch.arange(128) % 2 * 2 - 1

    def test_one_gate_two_displacements_and_native_logits(self):
        tail, a, b, w = self.tail, self.a, self.b, self.weights
        margin, logits, changes, gate = layer.steer(tail, a, b, w)
        self.assertEqual(margin.shape, (128,))
        self.assertEqual(logits.shape, (2, 128, 8))
        self.assertEqual(changes.shape, (2, 128, tail.width))
        # Normalizing by the Euclidean norm absorbs both square-root factors.
        expected = (torch.nn.functional.normalize(a["h"] - b["h"]) @ w[0]).tanh()
        torch.testing.assert_close(gate, expected)
        for j, rec in enumerate((a, b)):
            length = rec["h"].norm(dim=1) / tail.width**0.5
            delta = torch.outer((1 - 2 * j) * expected * length, w[1])
            torch.testing.assert_close(changes[j], delta)
            final = tail.replay(rec["h"] + delta, rec["skip"], rec["aux"])
            torch.testing.assert_close(logits[j], tail.project(final))
        torch.testing.assert_close(
            margin, (logits[0] - logits[1])[:, :2] @ torch.tensor([1.0, -1.0])
        )

    def test_role_reversal_and_no_access_to_candidate_values(self):
        a, b, w = self.a, self.b, self.weights
        out = layer.steer(self.tail, a, b, w)
        margin, logits, changes, gate = out
        swapped = layer.steer(self.tail, b, a, w)
        for left, right in zip(
            swapped, (-margin, logits.flip(0), changes.flip(0), -gate), strict=True
        ):
            torch.testing.assert_close(left, right, rtol=0, atol=0)

        # Only the role inputs may affect the choice. Neither dates nor
        # precomputed answer logits may substitute for a fresh decoder call.
        def distract(rec, day):
            return {
                **rec,
                "day": torch.full((128,), day),
                "logits": torch.zeros(128, 8),
            }

        alternate = layer.steer(self.tail, distract(a, 7), distract(b, 1), w)
        for actual, expected in zip(alternate, out, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_zero_gate_and_identical_roles(self):
        a, b, w = self.a, self.b, self.weights
        frozen = torch.stack((a["logits"], b["logits"]))
        for missing in (0, 1, slice(None)):
            weights = w.clone()
            weights[missing] = 0
            margin, logits, changes, _ = layer.steer(self.tail, a, b, weights)
            self.assertFalse(changes.any())
            torch.testing.assert_close(logits, frozen, rtol=0, atol=0)
            torch.testing.assert_close(
                margin, (frozen[0] - frozen[1])[:, 0] - (frozen[0] - frozen[1])[:, 1]
            )
        margin, _, changes, gate = layer.steer(self.tail, a, a, w)
        for x in (margin, changes, gate, layer.matched(a, a, w)):
            self.assertFalse(x.any())

    def test_matched_uses_two_independent_norms(self):
        a, b, w = self.a, self.b, self.weights
        expected = (
            sum(
                torch.nn.functional.normalize(a[key] - b[key]) @ w[j]
                for j, key in enumerate(("h", "final"))
            )
            / 2**0.5
        )
        torch.testing.assert_close(layer.matched(a, b, w), expected)
        torch.testing.assert_close(layer.matched(b, a, w), -expected)
        amplified = {**a, "final": b["final"] + 13 * (a["final"] - b["final"])}
        torch.testing.assert_close(layer.matched(amplified, b, w), expected)

    def test_no_grad_fit_optimizes_both_vectors_with_frozen_tail(self):
        original = self.tail.head.clone()
        with torch.no_grad():
            initial = (
                torch.randn(
                    2, self.tail.width, generator=torch.Generator().manual_seed(571)
                )
                * 0.01
            )
            p = schedule.schedule(571, "cpu")[0] // 32
            for mode in ("rank", "matched"):
                with self.subTest(mode=mode):
                    w, loss = layer.fit(
                        self.tail, self.a, self.b, self.signs, 571, mode
                    )
                    other, _ = layer.fit(
                        self.tail, self.a, self.b, -self.signs, 571, mode
                    )
                    margin = (
                        layer.steer(self.tail, self.a, self.b, initial)[0]
                        if mode == "rank"
                        else layer.matched(self.a, self.b, initial)
                    )
                    first = torch.nn.functional.softplus(
                        -self.signs[p] * margin[p]
                    ).mean()
                    torch.testing.assert_close(loss[0], first)
                    self.assertEqual(w.shape, (2, self.tail.width))
                    self.assertEqual(w.dtype, torch.float32)
                    self.assertEqual(loss.shape, (3,))
                    self.assertFalse(torch.is_grad_enabled())
                    for v in (w, other, loss):
                        self.assertTrue(torch.isfinite(v).all())
                        self.assertFalse(v.requires_grad)
                    self.assertTrue(((w - other).abs().amax(1) > 1e-6).all())
        torch.testing.assert_close(self.tail.head, original, rtol=0, atol=0)
        self.assertIsNone(self.tail.head.grad)

    def test_invalid_labels_and_training_shapes(self):
        s = self.signs
        for invalid in (s[:-1], s[:, None], s.float(), s.int(), s * 2, s.clamp_min(0)):
            with self.assertRaises(ValueError):
                layer.fit(self.tail, self.a, self.b, invalid, 571, "rank")
        short = {k: v[:-1] for k, v in self.a.items()}
        for a, b in ((short, self.b), (self.a, short)):
            with self.assertRaises(ValueError):
                layer.fit(self.tail, a, b, s, 571, "matched")
        with self.assertRaises(ValueError):
            layer.fit(self.tail, self.a, self.b, s, 571, "unknown")

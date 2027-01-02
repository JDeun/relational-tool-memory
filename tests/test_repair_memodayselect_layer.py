"""Check that each policy can be evaluated before another view is available."""

import unittest
from unittest.mock import patch

from test_repair_memodayrank_layer import Tail, torch

if torch is not None:
    import rtm_repair_memodaycontext_layer as baseline
    import rtm_repair_memodayselect_layer as layer


@unittest.skipIf(torch is None, "Requires PyTorch")
class SingleViewTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.enterContext(patch.object(baseline, "STEPS", 3))
        self.enterContext(patch.object(baseline, "BATCH", 16))
        g = torch.Generator().manual_seed(8584)
        self.tail = Tail(g)
        self.train = self.tail.features(g, 0.7)
        self.center = layer.centers(self.train)
        self.rec = self.tail.features(g, 1.9)
        self.signs = (torch.arange(128) % 2) * 2 - 1
        self.w = torch.randn((2, self.tail.width), generator=g)

    def unit(self, key):
        x = self.rec[key] - self.train[key].mean(0)
        return torch.nn.functional.normalize(x, dim=1)

    def test_internal_margin_and_raw_scale(self):
        tail, rec, w = self.tail, self.rec, self.w
        margin, logits, change, gate = layer.steer(tail, rec, self.center, w)
        expected = (self.unit("h") @ w[0]).tanh()
        rms = rec["h"].norm(dim=1) / tail.width**0.5
        delta = torch.outer(expected * rms, w[1])
        native = tail.project(tail.replay(rec["h"] + delta, rec["skip"], rec["aux"]))
        torch.testing.assert_close(gate, expected)
        torch.testing.assert_close(change, delta)
        torch.testing.assert_close(logits, native)
        torch.testing.assert_close(margin, native[:, 0] - native[:, 1])

    def test_no_edit_restores_original_logits(self):
        for j in (0, 1):
            w = self.w.clone()
            w[j] = 0
            margin, logits, change, _ = layer.steer(self.tail, self.rec, self.center, w)
            self.assertFalse(change.any())
            torch.testing.assert_close(logits, self.rec["logits"], rtol=0, atol=0)
            torch.testing.assert_close(margin, logits[:, 0] - logits[:, 1])

    def test_two_independent_norms_and_float_centers(self):
        train = {k: t.to(torch.bfloat16) for k, t in self.train.items()}
        center = layer.centers(train)
        self.assertEqual(set(center), {"h", "final"})
        for key, value in center.items():
            torch.testing.assert_close(value, train[key].float().mean(0))
        h = self.unit("h") @ self.w[0]
        final = self.unit("final") @ self.w[1]
        for mode, weights, expected in (
            ("linearH", self.w[0], h),
            ("linearF", self.w[1], final),
            ("matched", self.w, (h + final) / 2**0.5),
        ):
            actual = layer.score(None, self.rec, self.center, weights, mode)
            torch.testing.assert_close(actual, expected)

    def test_frozen_tail_training_and_per_request_inference(self):
        tail = self.tail
        original = tail.head.clone()
        with torch.no_grad():
            for mode in layer.MODES:
                with self.subTest(mode=mode):
                    weights, loss = layer.fit(tail, self.train, self.signs, 811, mode)
                    self.assertEqual(loss.shape, (3,))
                    self.assertFalse(torch.is_grad_enabled())
                    self.assertTrue(torch.isfinite(loss).all())
                    if mode == "mlp":
                        self.assertFalse(weights.training)
                        self.assertFalse(
                            any(p.requires_grad for p in weights.parameters())
                        )
                    else:
                        self.assertFalse(weights.requires_grad)
                        self.assertTrue(torch.isfinite(weights).all())
                        if mode in ("internal", "matched"):
                            self.assertEqual(weights.shape, (2, tail.width))
                            initial = (
                                torch.randn(
                                    2,
                                    tail.width,
                                    generator=torch.Generator().manual_seed(811),
                                )
                                * 0.01
                            )
                            self.assertTrue(
                                ((weights - initial).abs().amax(1) > 0).all()
                            )
                            p = baseline.schedule(811, "cpu")[0] // 32
                            start = layer.score(
                                tail, self.train, self.center, initial, mode
                            )
                            target = torch.nn.functional.softplus(
                                -self.signs[p] * start[p]
                            )
                            torch.testing.assert_close(loss[0], target.mean())
                        else:
                            self.assertEqual(weights.shape, (tail.width,))
                    whole = layer.score(tail, self.rec, self.center, weights, mode)
                    self.assertEqual(whole.shape, (128,))
                    # Remove stored predictions and all unrelated requests.
                    first = {k: v[:1] for k, v in self.rec.items() if k != "logits"}
                    one = layer.score(tail, first, self.center, weights, mode)
                    torch.testing.assert_close(one, whole[:1])
        torch.testing.assert_close(tail.head, original, rtol=0, atol=0)
        self.assertIsNone(tail.head.grad)

    def test_reject_ambiguous_or_wrong_sized_inputs(self):
        s = self.signs
        for bad in (s[:, None], s[:-1], s.float(), s * 2, s.clamp_min(0)):
            with self.assertRaises(ValueError):
                layer.fit(self.tail, self.train, bad, 811, "internal")
        short = {k: v[:-1] for k, v in self.train.items()}
        with self.assertRaises(ValueError):
            layer.fit(self.tail, short, s, 811, "matched")
        with self.assertRaises(ValueError):
            layer.fit(self.tail, self.train, s, 811, "unknown")
        with self.assertRaises(ValueError):
            layer.score(self.tail, self.rec, self.center, self.w, "unknown")

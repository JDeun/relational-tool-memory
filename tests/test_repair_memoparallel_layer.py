"""Synthetic routing and write checks using a small frozen decoder."""

import math
import unittest

import rtm_repair_memoparallel_layer as layer
import rtm_repair_memopick_layer as prior
import torch
from rtm_repair_memolearn_tail import Tail
from test_repair_memolearn_tail import Gemma4, Network


class Routing(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(211)
        torch.set_num_threads(1)
        self.tail = Tail(Network(Gemma4(3)), [3, 7])
        self.rec = self.tail.collect(torch.randint(11, (6, 4)))
        r = self.rec
        r["final"] = self.tail.replay(r["h"], r["skip"], r["aux"])
        self.key = torch.randn(6, 3, 19)
        self.errors = torch.tensor(
            [[0, 1], [1, 0], [0.2, 0.8], [0.9, 0.1], [0.7, 0.7], [0.5, 0.1]]
        )

    def test_exact_prior(self):
        equal = self.errors[:, :1].expand(-1, 2)
        for mode in ("internal", "external", "direct", "static"):
            with self.subTest(mode=mode):
                torch.manual_seed(75)
                reader = layer.Reader(5, mode)
                torch.manual_seed(75)
                original = prior.Reader(5, "internal" if mode == "static" else mode)
                actual = reader(
                    self.tail,
                    self.rec,
                    self.key,
                    self.errors if mode == "static" else equal,
                )
                expected = original(self.tail, self.rec, self.key)
                for a, b in zip(actual, expected, strict=True):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_reliability_and_state_logits(self):
        d = torch.tensor([4, -4, math.log(4), -math.log(9), 0, -math.log(3)])
        bias = torch.stack((d, -d, torch.zeros_like(d)), 1)
        for mode in ("direct", "internal", "constant"):
            model = layer.Reader(5, mode)
            logits = model.base.weights(prior.features(self.key)) + bias
            if mode == "direct":
                weights = model(None, None, self.key, self.errors)[2]
            else:
                with torch.no_grad():
                    model.correction.weight.normal_()
                h = self.rec["h"]
                state = torch.ones_like(h) if mode == "constant" else h
                hidden = model.hidden(state / prior.legacy.rms(state)).tanh()
                correction = model.correction(hidden - hidden.mean(1, keepdim=True))
                logits = logits + correction * self.errors.diff(dim=1).abs()
                weights = model(self.tail, self.rec, self.key, self.errors)[2]
            torch.testing.assert_close(weights, logits.softmax(-1))

    def test_reversal_and_bounds(self):
        for mode in layer.PATHS:
            with self.subTest(mode=mode):
                model = layer.Reader(5, mode)
                if mode not in ("direct", "static"):
                    with torch.no_grad():
                        model.correction.weight.normal_()
                logits, step, w = model(self.tail, self.rec, self.key, self.errors)
                rev, neg, flipped = model(self.tail, self.rec, -self.key, self.errors)
                self.assertEqual(logits.shape, (6, 2))
                self.assertEqual(w.shape, (6, 3))
                torch.testing.assert_close(w, flipped, atol=0, rtol=0)
                torch.testing.assert_close(w.sum(1), torch.ones(6))
                if mode == "direct":
                    self.assertIsNone(step)
                    torch.testing.assert_close(logits, -rev)
                else:
                    self.assertEqual(step.shape, (6, 5))
                    torch.testing.assert_close(step, -neg)
                    ref = self.rec["final" if mode == "external" else "h"]
                    relative = step / prior.legacy.rms(ref)
                    self.assertLessEqual(
                        relative.abs().max().item(), prior.LIMIT + 1e-7
                    )

    def test_matched_write_locations_and_constant_state(self):
        inside, outside, constant = (
            layer.Reader(5, m) for m in ("internal", "external", "constant")
        )
        with torch.no_grad():
            inside.correction.weight.normal_()
        outside.load_state_dict(inside.state_dict())
        constant.load_state_dict(inside.state_dict())
        r = self.rec
        h, final = r["h"], r["final"]
        a, da, wa = inside(self.tail, r, self.key, self.errors)
        # A stale captured final state must have no effect on the external baseline.
        b, db, wb = outside(self.tail, {**r, "final": final * 0}, self.key, self.errors)
        torch.testing.assert_close(wa, wb)
        torch.testing.assert_close(
            da / prior.legacy.rms(h), db / prior.legacy.rms(final)
        )
        torch.testing.assert_close(
            a, self.tail.project(self.tail.replay(h + da, r["skip"], r["aux"]))
        )
        torch.testing.assert_close(b, self.tail.project(final + db))
        self.assertFalse(torch.allclose(a, b))
        _, dc, wc = constant(self.tail, r, self.key, self.errors)
        _, dn, wn = constant(self.tail, {**r, "h": -h}, self.key, self.errors)
        torch.testing.assert_close(dc, dn)
        torch.testing.assert_close(wc, wn)
        self.assertFalse(torch.allclose(wc, wa))

    def test_gradients(self):
        for mode in ("internal", "external", "constant"):
            reader = layer.Reader(5, mode)
            self.assertEqual(reader.correction.weight.count_nonzero().item(), 0)
            logits, _, _ = reader(self.tail, self.rec, self.key, self.errors)
            logits[:, 0].sum().backward()
            for parameter in (reader.correction.weight, reader.raw):
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(parameter.grad.norm().item(), 0)
            self.assertTrue(all(p.grad is None for p in self.tail.net.parameters()))

    def test_parameter_counts(self):
        for width in (5, 1024, 1536):

            def cost(net):
                return sum(p.numel() for p in net.parameters() if p.requires_grad)

            base = cost(prior.Reader(width, "internal"))
            self.assertEqual(cost(layer.Reader(width, "static")), base)
            self.assertEqual(
                cost(layer.Reader(width, "direct")),
                cost(prior.Reader(width, "direct")) + 1,
            )
            for mode in ("internal", "external", "constant"):
                self.assertEqual(cost(layer.Reader(width, mode)), base + width * 8 + 25)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            layer.Reader(5, "unknown")
        model = layer.Reader(5, "internal")
        with self.assertRaises(ValueError):
            model(self.tail, self.rec, self.key[:, :, :-1], self.errors)
        for invalid in (
            None,
            self.errors[:1],
            self.errors[:, 0],
            self.errors.long(),
            *[
                torch.full_like(self.errors, value)
                for value in (-0.1, 1.1, math.nan, math.inf)
            ],
        ):
            with self.assertRaises(ValueError):
                model(self.tail, self.rec, self.key, invalid)

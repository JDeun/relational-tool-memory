"""Synthetic checks for three independently encoded memory slots."""

import unittest

import rtm_repair_memoseparate_layer as layer
import torch
from rtm_repair_memolearn_tail import Tail
from test_repair_memolearn_tail import Gemma4, Network


class Separate(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(562)
        torch.set_num_threads(1)
        self.tail = Tail(Network(Gemma4(3)), [3, 7])
        self.rec = self.tail.collect(torch.randint(11, (5, 4)))
        self.key = torch.randn(5, 3, 19)
        self.trust = torch.tensor(
            [[0, 1], [1, 0], [0.35, 0.1], [0.2, 0.2], [0.1, 0.35]]
        )

    def test_budgets_and_unpaired_control(self):
        for width in (5, 1024, 1536):
            for mode in layer.PATHS:
                model = layer.Reader(width, mode)
                self.assertTrue(all(p.requires_grad for p in model.parameters()))
                self.assertEqual(
                    sum(p.numel() for p in model.parameters()), 12 * (57 + 2 * width)
                )
        torch.manual_seed(784001)
        internal = layer.Reader(5, "internal")
        torch.manual_seed(784001)
        control = layer.Reader(5, "unpaired")
        args = (self.tail, self.rec, self.key, self.trust)
        for x, y in zip(internal(*args), control(*args), strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_slot_inputs_and_norms(self):
        model = layer.Reader(5, "internal")
        expected = []
        for i, encoder in enumerate(model.encoders):
            x = self.key[:, i]
            blocks = encoder.weight.chunk(3, dim=1)
            factors = [torch.ones(5), *(1 - 2 * self.trust).T]
            expected.append(
                sum(
                    (x @ w.T) * f[:, None] for w, f in zip(blocks, factors, strict=True)
                )
            )
        code = torch.stack(expected, 1).tanh()
        torch.testing.assert_close(model.encode(self.key, self.trust), code)
        h = self.rec["h"]
        q = h / h.square().mean(1, keepdim=True).sqrt()
        conditioned = code * (1 + 0.25 * (q @ model.condition.weight.T).tanh()).view(
            5, 3, 4
        )
        _, delta, norms = model(self.tail, self.rec, self.key, self.trust)
        torch.testing.assert_close(norms, conditioned.square().sum(-1).sqrt())
        raw = conditioned.flatten(1) @ model.write.weight.T
        torch.testing.assert_close(delta, layer.rms(h) * 0.025 * (raw / 0.025).tanh())

    def test_dropping_one_slot_matches_zeroing_only_that_input(self):
        model = layer.Reader(5, "internal")
        code = model.encode(self.key, self.trust)
        for i in range(3):
            kept = [k for k in range(3) if k != i]
            key = self.key.clone()
            key[:, i] = 0
            subset = model.encode(key, self.trust)
            torch.testing.assert_close(subset[:, kept], code[:, kept], atol=0, rtol=0)
            self.assertEqual(subset[:, i].count_nonzero().item(), 0)
            self.assertGreater(code[:, i].norm().item(), 0)
            dropped = model(self.tail, self.rec, self.key, self.trust, drop=i)
            zeroed = model(self.tail, self.rec, key, self.trust)
            for a, b in zip(dropped, zeroed, strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            self.assertEqual(dropped[2][:, i].count_nonzero().item(), 0)

    def test_early_average_loses_identity(self):
        early = layer.Reader(5, "early")
        inside = layer.Reader(5, "internal")
        inside.load_state_dict(early.state_dict())
        baseline = early.encode(self.key, self.trust)
        permuted = self.key.roll(1, 1)
        torch.testing.assert_close(early.encode(permuted, self.trust), baseline)
        averaged = self.key.mean(1, keepdim=True).expand_as(self.key)
        torch.testing.assert_close(inside.encode(averaged, self.trust), baseline)
        self.assertFalse(
            torch.allclose(
                inside.encode(self.key, self.trust), inside.encode(permuted, self.trust)
            )
        )

    def test_reversal_bound_and_empty_memory(self):
        r = self.rec
        final = self.tail.replay(r["h"], r["skip"], r["aux"])
        for mode in layer.PATHS:
            model = layer.Reader(5, mode)
            logits, delta, norm = model(self.tail, r, self.key, self.trust)
            self.assertEqual(logits.shape, (5, 2))
            self.assertEqual(norm.shape, (5, 3))
            _, rev, magnitude = model(self.tail, r, -self.key, self.trust)
            torch.testing.assert_close(rev, -delta)
            torch.testing.assert_close(magnitude, norm)
            state = final if mode == "external" else r["h"]
            self.assertLessEqual(
                (delta / layer.rms(state)).abs().max().item(), 0.0250001
            )
            empty, step, norms = model(
                self.tail, r, torch.zeros_like(self.key), self.trust
            )
            self.assertEqual(step.count_nonzero().item(), 0)
            self.assertEqual(norms.count_nonzero().item(), 0)
            torch.testing.assert_close(empty, self.tail.project(final))

    def test_write_location_and_constant_modulation(self):
        inside = layer.Reader(5, "internal")
        outside = layer.Reader(5, "external")
        constant = layer.Reader(5, "constant")
        outside.load_state_dict(inside.state_dict())
        constant.load_state_dict(inside.state_dict())
        r = self.rec
        h = r["h"]
        final = self.tail.replay(h, r["skip"], r["aux"])
        a, dx, nx = inside(self.tail, r, self.key, self.trust)
        b, dy, ny = outside(self.tail, r, self.key, self.trust)
        torch.testing.assert_close(nx, ny)
        torch.testing.assert_close(dx / layer.rms(h), dy / layer.rms(final))
        torch.testing.assert_close(
            a, self.tail.project(self.tail.replay(h + dx, r["skip"], r["aux"]))
        )
        torch.testing.assert_close(b, self.tail.project(final + dy))
        c, d, n = constant(self.tail, r, self.key, self.trust)
        f, g, m = constant(self.tail, {**r, "h": -h}, self.key, self.trust)
        torch.testing.assert_close(d, g)
        torch.testing.assert_close(n, m)
        self.assertFalse(torch.allclose(c, f))
        self.assertFalse(torch.allclose(n, nx))

    def test_gradients_and_frozen_tail(self):
        for mode in layer.PATHS:
            model = layer.Reader(5, mode)
            logits, _, _ = model(self.tail, self.rec, self.key, self.trust)
            logits[:, 0].sum().backward()
            for p in model.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(p.grad.norm().item(), 0)
        self.assertTrue(all(p.grad is None for p in self.tail.net.parameters()))
        model = layer.Reader(5, "internal")
        model(self.tail, self.rec, self.key, self.trust, drop=1)[0][
            :, 0
        ].sum().backward()
        self.assertEqual(model.encoders[1].weight.grad.count_nonzero().item(), 0)

    def test_invalid(self):
        for width in (-1, 0, True, 2.5):
            with self.assertRaises(ValueError):
                layer.Reader(width, "internal")
        with self.assertRaises(ValueError):
            layer.Reader(5, "unknown")
        m = layer.Reader(5, "internal")
        for key in (
            None,
            self.key[:0],
            self.key[:, :, :18],
            self.key.long(),
            self.key * float("nan"),
        ):
            with self.assertRaises(ValueError):
                m.encode(key, self.trust)
        for trust in (
            None,
            self.trust[:1],
            self.trust.long(),
            self.trust + 1,
            -self.trust,
            self.trust * float("nan"),
        ):
            with self.assertRaises(ValueError):
                m.encode(self.key, trust)
        for drop in (True, -1, 3, 1.0, "past"):
            with self.assertRaises(ValueError):
                m(self.tail, self.rec, self.key, self.trust, drop=drop)
        with self.assertRaises(ValueError):
            m(self.tail, {**self.rec, "h": self.rec["h"][:1]}, self.key, self.trust)

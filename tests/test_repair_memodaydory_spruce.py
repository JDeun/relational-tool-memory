import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_spruce as s
import torch


class SpruceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s.a.t.setup()
        cls.stack = s.a.t.make(17704)
        cls.tokens = torch.tensor([[5, 0, 31], [5, 5, 8]])
        cls.change = torch.arange(-24, 24, dtype=s.DT).view(2, 24) / 100

    def test_clean_full_prefix_and_current_operator(self):
        ref = s.reference(self.stack, self.tokens)
        self.assertEqual(ref.shape, (2, 3, 32))
        for site in s.SITES:
            base, op = s.base(self.stack, site)
            self.assertEqual(base.shape, (1, 24))
            self.assertEqual(op.shape, (8, 24))
            self.assertEqual(int(torch.linalg.matrix_rank(op)), 8)
            state, clean = s.trace(
                self.stack, site, self.tokens, torch.zeros_like(self.change)
            )
            torch.testing.assert_close(state, base.expand_as(state), atol=1e-12, rtol=0)
            torch.testing.assert_close(clean, ref, atol=1e-12, rtol=0)
            _, _, right = torch.linalg.svd(op)
            saved, written = s.trace(self.stack, site, self.tokens, right[-2:])
            torch.testing.assert_close(saved, state + right[-2:])
            torch.testing.assert_close(written[:, 0], clean[:, 0], atol=1e-12, rtol=0)
            self.assertGreater(float((written[:, 1:] - clean[:, 1:]).abs().max()), 1e-8)

    def test_direct_injection_and_downstream_updates(self):
        emit = s.g.emit
        states, shifts = [], []

        def capture(layer, h, x, u, r, state, count, effect):
            states.append(state.clone())
            if effect is not None:
                shifts.append(effect.flatten(1))
            return emit(layer, h, x, u, r, state, count, effect)

        with patch.object(s.g, "emit", capture):
            s.trace(self.stack, 0, self.tokens, torch.zeros_like(self.change))
            clean = torch.stack(states).reshape(4, 3, 2, 24)
            states.clear()
            s.trace(self.stack, 0, self.tokens, self.change, True)
            direct = torch.stack(states).reshape_as(clean)
        self.assertEqual(len(shifts), 3)
        _, op = s.base(self.stack, 0)
        torch.testing.assert_close(shifts[0], self.change @ op.T, atol=1e-12, rtol=0)
        self.assertTrue(torch.equal(direct[:, 0], clean[:, 0]))
        self.assertFalse(torch.equal(direct[1:, 1:], clean[1:, 1:]))

    def test_write_once_even_if_five_repeats(self):
        before = [p.state.clone() for p in self.stack.prev]
        for site in s.SITES:
            saved, literal = s.trace(self.stack, site, self.tokens, self.change)
            check, direct = s.trace(self.stack, site, self.tokens, self.change, True)
            torch.testing.assert_close(saved, check)
            s.compare(literal, direct)
            state, first = s.trace(self.stack, site, self.tokens[:, :1], self.change)
            torch.testing.assert_close(state, saved)
            torch.testing.assert_close(first, literal[:, :1])
        for prior, original in zip(self.stack.prev, before, strict=True):
            self.assertTrue(torch.equal(prior.state, original))

    def test_reject_invalid_inputs_and_tiny_argmax_flip(self):
        for tokens in (
            torch.tensor([[4], [5]]),
            torch.tensor([[5, -1], [5, 7]]),
            torch.tensor([[5, 32], [5, 7]]),
            self.tokens.float(),
        ):
            with self.assertRaises(ValueError):
                s.trace(self.stack, 2, tokens, self.change)
        with self.assertRaises(ValueError):
            s.trace(self.stack, 0, self.tokens, self.change.float())
        with self.assertRaises(ValueError):
            s.base(self.stack, 3)
        scores = torch.tensor([[[0.0, 1e-12]]], dtype=s.DT)
        with self.assertRaises(ArithmeticError):
            s.compare(scores, scores.flip(-1))

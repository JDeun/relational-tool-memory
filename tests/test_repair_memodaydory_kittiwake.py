import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import rtm_repair_memodaydory_kittiwake as k
import torch


class ReadTimeKeys(unittest.TestCase):
    def test_transmission_correction_and_irrelevant_probe(self):
        a = torch.ones((1, 8), dtype=k.DT)
        b = a.clone()
        b[:, 3:] *= -1
        pairs = torch.stack((a, b), dim=-1)
        reported = torch.tensor([[1, -1, -1, 1, 1, 1, -1, -1]], dtype=k.DT)
        before = k.weights(pairs, reported)
        self.assertEqual(before.tolist(), [[0.75, 0.25]])
        reported[:, 0].neg_()
        self.assertTrue(torch.equal(k.weights(pairs, reported), before))
        reported[:, 3].neg_()
        self.assertEqual(k.weights(pairs, reported).tolist(), [[0.25, 0.75]])

    def test_separate_channel_and_report_noise(self):
        a = torch.ones((2, 8), dtype=torch.long)
        noise = torch.ones_like(a)
        noise[1, 6] = 0
        with patch.object(
            torch, "randint", side_effect=[torch.tensor([0, 1]), a, noise]
        ):
            pairs, source, target = k.probes(None, 2)
        self.assertTrue(torch.equal(target, k.u.SIGNS.T))
        self.assertEqual(source[1].tolist(), [1, 1, 1, -1, -1, -1, 1, -1])
        self.assertAlmostEqual(float(k.weights(pairs, source)[1, 0]), 1 / 28)

    def test_keys_from_public_token_only(self):
        q = torch.tensor([[1.0, 0, 0], [0, 1.0, 0]], dtype=k.DT)
        expected = torch.tensor([-1, 1, 0], dtype=k.DT) / (1 + 1e-4)
        torch.testing.assert_close(k.key_fit(q), expected)

    def test_exact_read_expansion(self):
        state = torch.arange(48, dtype=k.DT).reshape(2, 4, 3, 2)
        original = state.clone()
        q = torch.tensor(
            [[[2, -1, 3], [2, 1, -4]], [[1, -2, 0], [2, 0, 1]]], dtype=k.DT
        )
        key = torch.tensor([0.25, -1, 2], dtype=k.DT)
        w = torch.tensor([[0.75, 0.25], [0.5, 0.5]], dtype=k.DT)
        edited = k.temporary(state, key, w)
        self.assertTrue(torch.equal(original, state))
        self.assertTrue(torch.equal(edited[:, 1:], state[:, 1:]))
        heads = k.g.s.unit(q).repeat_interleave(2, 1)
        difference = ((edited - state) * heads[..., None]).sum(-2) / math.sqrt(3)
        torch.testing.assert_close(difference, k.reduced(q, key, w))

    def test_folds_by_tool_and_tied_positions(self):
        y = torch.tensor([[-1, 1], [1, -1]], dtype=k.DT).repeat(3, 1)
        z = torch.zeros((2, 6, 2, 1), dtype=k.DT)
        rows = {0: z.clone(), 2: z.clone(), 4: z.clone()}
        rows[2][0, :, :, 0] = y
        rows[4][0, :, :, 0] = y
        counts, route = k.choose(rows, y)
        self.assertEqual(counts.tolist(), [[6, 12, 12], [6, 6, 6]])
        self.assertEqual(route, [2, 0])

    def test_mock_stack_agreement_and_restoration(self):
        token_data = torch.arange(32 * 8, dtype=k.DT).reshape(32, 8) / 32
        net = SimpleNamespace(w={"model.embed_tokens.weight": token_data})
        stack = SimpleNamespace(
            ctx=SimpleNamespace(net=net), nets=[net] * 3, prev=[None] * 3
        )

        def project(net, prev, x, count):
            state = torch.zeros((len(x), 4, 3, 2), dtype=k.DT)
            q = x[:, :6].reshape(len(x), 2, 3)
            return SimpleNamespace(state=state, tail=x[:, :2]), x, q

        def emit(net, h, x, inputs, q, source, count, delta, kind):
            heads = k.g.s.unit(q).repeat_interleave(2, 1)
            raw = (source * heads[..., None]).sum(-2) / math.sqrt(3)
            if delta is not None:
                raw += delta
            return x + raw.flatten(1)

        a = torch.ones((6, 8), dtype=k.DT)
        b = a.clone()
        b[:, 3:] *= -1
        pairs = torch.stack((a, b), -1)
        source = a.clone()
        source[1::2] = b[1::2]
        y = k.u.SIGNS.T.repeat(3, 1)
        w = k.weights(pairs, source)
        with (
            patch.object(k.t, "expand", return_value=None),
            patch.object(k.g, "project", side_effect=project),
            patch.object(k.g, "emit", side_effect=emit),
        ):
            head = k.train(stack, pairs, source, y)
            snap = k.selected(stack, head, w)
            out, diff = k.predict(stack, head, snap)
            self.assertEqual(len(out), 11)
            self.assertLessEqual(max(diff.values()), k.TOL)
            self.assertTrue(
                torch.equal(out["selected"][:, :, [0, 3]], out["base"][:, :, [0, 3]])
            )
            self.assertTrue(torch.equal(out["channel"], y.expand(2, -1, -1)))
            self.assertEqual(
                max(k.verify(snap, k.selected(stack, head, w)).values()), 0
            )
            with self.assertRaises(ArithmeticError):
                k.verify(snap, k.selected(stack, head, w.flip(-1)))

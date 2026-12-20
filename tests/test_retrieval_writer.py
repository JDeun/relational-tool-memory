"""Verify an answer-only edit using toy hidden states and shuffled text."""

import io
import math
import unittest
from contextlib import redirect_stdout

import numpy as np
import rtm_identifier_data as data
import rtm_retrieval_writer as writer
import torch
from test_prefix_intervene import Toy, _tokens


def _expected(margins, header, end, coeff):
    active = [
        math.atanh(min(1 - 1e-6, max(-1 + 1e-6, float(m)))) for m in margins[:end]
    ]
    content = math.fsum(active[header:]) / (end - header)
    start = math.fsum(active[:header]) / header
    return coeff[0] * content + coeff[1] * start + coeff[2] * active[-1]


class RetrievalWriter(unittest.TestCase):
    def test_signed_signal_and_clipping(self):
        alpha = torch.tensor(
            [[1, -1, 0.25, -0.75, 0, 0], [0.25, 0.75, -1, 0.5, 0.125, 0]]
        )
        ends = [4, 5]
        mask = torch.arange(6)[None] < torch.tensor(ends)[:, None]
        weights = torch.tensor([[1.0, 2.0, -3.0], [0.5, -4.0, 0.25]])
        expected = [
            _expected(alpha[i], 2, n, weights[i].tolist()) for i, n in enumerate(ends)
        ]
        actual = writer.signal(alpha, mask, 2, weights)
        self.assertEqual(actual.dtype, torch.float64)
        np.testing.assert_allclose(actual.numpy(), expected, rtol=0, atol=1e-12)
        self.assertTrue(torch.equal(writer.signal(-alpha, mask, 2, weights), -actual))
        for n in (0, 4, 5):
            with self.assertRaises(ValueError):
                writer.signal(alpha, mask, n, weights)
        for index in (2, 5):
            bad = mask.clone()
            bad[1, index] = ~bad[1, index]
            with self.assertRaises(ValueError):
                writer.signal(alpha, bad, 2, weights)
        alpha[0, 4] = 0.1
        with self.assertRaises(ValueError):
            writer.signal(alpha, mask, 2, weights)

    def test_only_last_position_changes_across_intervention_and_swap(self):
        net = Toy()
        ids = torch.tensor([[1, 5, 7, 2, 3, 4], [1, 5, 8, 2, 4, 7]])
        active = torch.arange(6)[None] < torch.tensor([[4], [5]])
        keys = torch.tensor(
            [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[0.0, 0.0, 1.0], [1.0, 2.0, 0.0]]]
        )
        theta = torch.tensor(
            [[1.0, 2.0, 0.5], [9.0, 9.0, 9.0], [-2.0, 1.0, -1.0]], dtype=torch.float64
        )
        saved = torch.full((3,), torch.nan, dtype=torch.float64)
        make = writer.writer(theta, torch.tensor([1, 5]), saved)
        rows = [2, 0]
        edit = make(rows, ids, active)
        expected_mask = torch.zeros_like(active)
        expected_mask[:, -1] = True
        self.assertTrue(torch.equal(edit[1], expected_mask))
        value = torch.tensor([3.0, -4.0, 0.0])

        def read(k):
            return writer.middle.intervention(
                net, net.block, ids, k, value, active, [0, 1], writer=edit
            )

        scores, alpha = read(keys)
        joint, base, swapped = net.block.hidden.chunk(3)
        self.assertTrue(torch.equal(base, net.hidden(ids)))
        self.assertTrue(torch.equal(joint[:, :-1], base[:, :-1]))
        self.assertTrue(torch.equal(swapped[:, :-1], base[:, :-1]))
        self.assertFalse(torch.equal(joint[:, -1], base[:, -1]))
        self.assertTrue(torch.isnan(saved[1]))
        for i, row in enumerate(rows):
            z = _expected(alpha[i], 2, int(active[i].sum()), theta[row].tolist())
            self.assertAlmostEqual(float(saved[row]), z, places=12)
            shift = 0.05 * math.tanh(z) * base[i, -1].norm() * value / 5
            torch.testing.assert_close(joint[i, -1], base[i, -1] + shift)
            torch.testing.assert_close(swapped[i, -1], base[i, -1] - shift)
        reversed_scores, reversed_alpha = read(keys.flip(1))
        self.assertTrue(torch.equal(reversed_scores, scores[[2, 1, 0]]))
        self.assertTrue(torch.equal(reversed_alpha, -alpha))
        self.assertTrue(torch.equal(read(keys)[0], scores))
        self.assertFalse(net.block._forward_pre_hooks)
        wrong = ids.clone()
        wrong[1, 1] += 1
        with self.assertRaisesRegex(ValueError, "header"):
            make(rows, wrong, active)
        saved[2] += 20
        with self.assertRaisesRegex(ValueError, "Nonrepeatable"):
            make(rows, ids, active)[0](base, keys, value, active)

    def test_attend_retains_display_tokens_and_model_specific_coefficients(self):
        messages = np.array([[f"alpha {i}", f"beta {i}"] for i in range(28)])
        notes = np.array([f"test {i}" for i in range(112)]).reshape(28, 2, 2)
        text = data.pack(messages, notes)
        theta = np.random.default_rng(49).normal(size=(224, 3))
        text.update(
            qwenTheta=-theta,
            gemmaTheta=theta,
            qwenHeader=np.array([99]),
            gemmaHeader=np.array([1, ord("P"), ord("r")]),
        )
        with redirect_stdout(io.StringIO()):
            meta, out = writer.attend(Toy(), _tokens, "gemma", text, [0, 1])
        self.assertEqual(meta["write"], "answer prompt token only")
        self.assertEqual(out["signal"].shape, (224,))
        self.assertTrue(np.any(np.abs(out["signal"]) > 1e-5))
        offset = 0
        for i, prompt in enumerate(text["direct"]):
            n = len(prompt.encode()) + 1
            end = len(prompt.partition("Which error")[0].encode()) + 1
            indices = slice(offset, offset + n)
            np.testing.assert_array_equal(out["tokens"][indices], [1, *prompt.encode()])
            self.assertEqual(out["lengths"][i], n)
            self.assertEqual(out["counts"][i, 0], end)
            margin = out["margins"][indices]
            self.assertFalse(margin[end:].any())
            self.assertAlmostEqual(
                out["signal"][i], _expected(margin, 3, end, theta[i]), places=12
            )
            offset += n
        self.assertEqual(offset, len(out["tokens"]))

"""Exercise the prefix intervention hooks with a small causal tensor pipeline."""

import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_identifier_data as data
import rtm_prefix_intervene as m
import torch


def _tokens(text, return_tensors):
    return SimpleNamespace(input_ids=torch.tensor([[1, *text.encode()]]))


class Block(torch.nn.Module):
    def forward(self, hidden, side):
        self.hidden = hidden.clone()
        # A write early in the sequence can affect the last output, even if
        # the hook leaves the final token and the second argument unchanged.
        return hidden.cumsum(1) + side


class Toy:
    def __init__(self):
        self.block = Block()
        self.model = SimpleNamespace(
            language_model=SimpleNamespace(layers=[None, self.block])
        )
        self.lm_head = SimpleNamespace(
            weight=torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        )
        self.perturb = None
        self.fail = False

    @staticmethod
    def hidden(ids):
        x = ids.float()
        return torch.stack([x, (x % 7).cumsum(1), (x % 11).cumsum(1)], dim=-1)

    def __call__(self, input_ids, use_cache, logits_to_keep):
        h = self.hidden(input_ids)
        if self.perturb is not None:
            h[self.perturb, 0, 0] += 1
        out = self.block(h, torch.ones_like(h))
        if self.fail:
            raise RuntimeError("Synthetic forward error")
        logits = out[:, -logits_to_keep:] @ self.lm_head.weight.T
        return SimpleNamespace(logits=logits)


class PrefixIntervention(unittest.TestCase):
    def setUp(self):
        self.net = Toy()
        self.block = self.net.block
        self.ids = torch.tensor([[1, 2, 9, 4, 3], [1, 3, 2, 6, 4]])
        self.keys = torch.tensor(
            [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[2.0, 1.0, 0.0], [0.0, 0.0, 1.0]]]
        )
        self.value = torch.tensor([1.0, -1.0, 0.0])
        self.active = torch.arange(5)[None] < torch.tensor([[2], [3]])

    def tearDown(self):
        self.assertFalse(self.block._forward_pre_hooks)

    def read(self, keys):
        return m.intervention(
            self.net, self.block, self.ids, keys, self.value, self.active, [0, 1]
        )

    def test_boundary_accepts_only_complete_or_short_retokenized_prefix(self):
        seq = torch.tensor([1, 2, 3, 4, 5, 6])

        def check(tokens):
            def tokenizer(text, return_tensors):
                return SimpleNamespace(input_ids=torch.tensor([tokens]))

            return m.boundary(tokenizer, "prefix", seq)

        self.assertEqual(check([1, 2, 3]), (3, 0))
        self.assertEqual(check([1, 2, 3, 8]), (3, 1))
        self.assertEqual(check([1, 2, 3, 8, 9]), (3, 2))
        for bad in ([1, 8], [1, 2, 3, 8, 9, 7], seq.tolist()):
            with self.assertRaises(ValueError):
                check(bad)

    def test_trace_recovers_pre_block_endpoints_in_input_order(self):
        texts = ["longer", "a", "xy", "β", "x", "alphabet"] + list("0123456789")
        keys, ids = m.trace(_tokens, texts, self.block, self.net)
        self.assertEqual(len(ids), len(texts))
        for i, text in enumerate(texts):
            expected = torch.tensor([[1, *text.encode()]])
            np.testing.assert_array_equal(ids[i], expected[0].numpy())
            torch.testing.assert_close(keys[i], self.net.hidden(expected)[0, -1])

    def test_no_write_sign_reversal_inactive_tokens_and_restoration(self):
        keys = self.keys.clone()
        plain = self.net(self.ids, False, 1).logits[:, -1]
        scores, alpha = self.read(keys)
        joint, no_write, reverse = self.block.hidden.chunk(3)
        expected = self.net.hidden(self.ids)
        self.assertTrue(torch.equal(no_write, expected))
        self.assertTrue(torch.equal(scores[1], plain))
        self.assertFalse(torch.equal(scores[0], plain))
        self.assertTrue(torch.equal(joint[~self.active], expected[~self.active]))
        self.assertTrue(torch.equal(reverse[~self.active], expected[~self.active]))
        self.assertFalse(alpha[~self.active].any())
        cosine = torch.cosine_similarity(expected[:, :, None], keys[:, None], dim=-1)
        margin = torch.tanh((cosine[:, :, 0] - cosine[:, :, 1]) * (3**0.5 / 2))
        torch.testing.assert_close(alpha, margin * self.active)
        torch.testing.assert_close(joint - expected, expected - reverse)
        switched, negated = self.read(keys.flip(1))
        self.assertTrue(torch.equal(negated, -alpha))
        self.assertTrue(torch.equal(switched, scores[[2, 1, 0]]))
        self.assertTrue(torch.equal(self.read(keys)[0], scores))
        self.assertTrue(torch.equal(keys, self.keys))

    def test_identical_hidden_groups_required_and_exception_hooks_removed(self):
        for index in (2, 5):
            self.net.perturb = index
            with self.assertRaisesRegex(ValueError, "different hidden states"):
                self.read(self.keys)
            self.assertFalse(self.block._forward_pre_hooks)
        self.net.perturb = None
        self.net.fail = True
        with self.assertRaisesRegex(RuntimeError, "Synthetic"):
            self.read(self.keys)
        self.assertFalse(self.block._forward_pre_hooks)
        with self.assertRaisesRegex(RuntimeError, "Synthetic"):
            m.endpoint(self.block, self.net, self.ids)
        self.assertFalse(self.block._forward_pre_hooks)
        self.net.fail = False
        torch.testing.assert_close(
            m.endpoint(self.block, self.net, self.ids), self.net.hidden(self.ids)[:, -1]
        )

    def test_hook_rejects_contaminated_edits(self):
        ones = torch.ones_like(self.active, dtype=torch.float32)
        unchanged = self.net.hidden(self.ids)
        with (
            patch.object(m.core, "apply_memory", return_value=(unchanged, ones)),
            self.assertRaisesRegex(ValueError, "antisymmetric"),
        ):
            self.read(self.keys)
        with (
            patch.object(
                m.core,
                "apply_memory",
                side_effect=[(unchanged + 1, ones), (unchanged, -ones)],
            ),
            self.assertRaisesRegex(ValueError, "Inactive"),
        ):
            self.read(self.keys)

    def test_display_order_and_choice_independent_causal_prefix(self):
        messages = np.array([[f"left {i}", f"right {i}"] for i in range(28)])
        notes = np.array([f"note {i}" for i in range(112)]).reshape(28, 2, 2)
        text = data.pack(messages, notes)
        with redirect_stdout(io.StringIO()):
            meta, out = m.attend(self.net, _tokens, "toy", text, [0, 1])
        self.assertTrue(meta["audited"])
        self.assertEqual(out["keys"].shape, (56, 3))
        self.assertEqual(out["logits"].shape, (3, 224, 2))
        positions = np.r_[0, np.cumsum(out["lengths"])]
        per_note = {}
        for i, display in enumerate(text["direct"]):
            sl = slice(positions[i], positions[i + 1])
            prefix = display.partition("Which error message fits?")[0]
            keep = len(prefix.encode()) + 1
            np.testing.assert_array_equal(out["counts"][i], [keep, 0])
            np.testing.assert_array_equal(out["tokens"][sl], [1, *display.encode()])
            margin = out["margins"][sl]
            self.assertFalse(margin[keep:].any())
            if prefix in per_note:
                prior_ids, prior_margin = per_note.pop(prefix)
                np.testing.assert_array_equal(out["links"][i], prior_ids[::-1])
                np.testing.assert_allclose(
                    margin[:keep], -prior_margin, atol=1e-6, rtol=0
                )
            else:
                per_note[prefix] = out["links"][i], margin[:keep]
        self.assertFalse(per_note)

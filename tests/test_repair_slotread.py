"""Check the one-pass hook, sign orientation, edit and training contracts."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_slotread_data as src
import rtm_repair_slotread_layer as layer
import rtm_repair_slotread_policy as policy
import rtm_repair_slotread_run as run
import rtm_repair_slotread_score as score
import rtm_repair_slotread_verify as audit
import torch


class SlotRead(unittest.TestCase):
    def test_requested_sign_from_displays(self):
        train = np.arange(48) % 2
        target = (1.0 - 2.0 * train[:, None]) * np.array([1.0, -1.0])
        h = np.repeat(target[:, :, None, None], 2, axis=2)
        coeff = layer.fit(h, train)
        head = layer.Readout(*coeff)
        signs = np.tile(src.SIGNS[1:3], (96, 1))
        y = head(torch.from_numpy(h.reshape(192, 1)), torch.from_numpy(signs)).numpy()
        z = policy.decode(h, coeff)
        np.testing.assert_allclose(y.reshape(48, 2, 2), z)
        np.testing.assert_array_equal(np.sign(z), target[..., None] * [-1, 1])
        observed = policy.vote(policy.canonical(z))
        for order in range(2):
            np.testing.assert_array_equal(observed[order], src.SIGNS[:, train].T)
        with self.assertRaises(ValueError):
            layer.fit(np.zeros_like(h), train)

    def test_hook_live_cleanup(self):
        model = torch.nn.Module()
        block = torch.nn.Identity()
        model.model = SimpleNamespace(language_model=SimpleNamespace(layers=[block]))
        model.lm_head = torch.nn.Identity()

        def forward(input_ids, **kw):
            a = block(input_ids)
            return SimpleNamespace(logits=model.lm_head(a.sum(1, keepdim=True)))

        model.forward = forward
        x = torch.ones((2, 3, 2))
        loc = torch.tensor([[0, 1], [0, 1]])
        delta = torch.ones((2, 2, 2))
        module = layer.Readout(
            np.zeros(2), np.array(1.0), np.array([1.0, 0.0, 0.0, 0.0, 0.0])
        )
        with patch.object(run.prev.base, "block", return_value=0):
            raw = run.forward(
                model, [0, 1], x, loc, delta, module, torch.tensor([[1, -1], [-1, -1]])
            )
        np.testing.assert_allclose(raw["score"], [3 + 2 * np.sqrt(2), -1])
        self.assertFalse(block._forward_pre_hooks)
        self.assertFalse(model.lm_head._forward_pre_hooks)
        np.testing.assert_array_equal(
            model(input_ids=x).logits.numpy(), np.full((2, 1, 2), 3.0)
        )

    def test_ledger_repair(self):
        flip = np.zeros((17, 21))
        flip[:, 20] = 1.0
        m, a, b = layer.exercise(flip)
        original = m()
        m.replace(36, b)
        self.assertEqual(int((m() != original).sum()), 42)
        m.replace(36, a)
        torch.testing.assert_close(m(), original)

    def test_score_matches_moments_even_for_bad_readers(self):
        rng = np.random.default_rng(6915)
        pair, side, _, _ = src.keys()
        x = rng.integers(-1, 2, (2, 10, 2, 2, 48, 4))
        x[:, 9] = 0
        x[:, 6] = src.SIGNS.T[:, None, :]
        data = {
            "pair": pair,
            "outputs": np.arange(48).reshape(8, 3, 2),
            "flip": np.zeros((17, 21)),
        }
        r, c = score.expected(data, x, side)
        np.testing.assert_allclose(
            r, audit.expected(data["flip"], x, side), atol=1e-13, rtol=0
        )
        np.testing.assert_array_equal(c[:, 9], np.ones(2))
        result = score.screen(data, r, np.zeros(2, dtype=bool))
        self.assertFalse(result["unique"].any())
        self.assertEqual(result["leave"].shape, (8, 2))

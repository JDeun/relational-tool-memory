"""Causal marker positions, signed transfer and direct controls."""

import unittest
from types import SimpleNamespace as NS

import numpy as np
import rtm_repair_binding_data as data
import rtm_repair_binding_policy as policy
import rtm_repair_binding_run as run
import torch


class Reader:
    def __init__(self):
        self.model = NS(
            language_model=NS(layers=[torch.nn.Identity() for _ in range(4)])
        )
        self.lm_head = NS(weight=torch.ones(2, 2))

    def __call__(self, input_ids, use_cache, logits_to_keep):
        x = torch.stack([input_ids.float(), torch.ones_like(input_ids).float()], dim=-1)
        self.before = x
        self.after = self.model.language_model.layers[2](x)
        y = (self.after * input_ids[..., None]).sum(1)
        return NS(logits=y[:, None])


class BindingRun(unittest.TestCase):
    def setUp(self):
        self.net = Reader()
        self.where = torch.tensor([[1, 3, 5, 7], [0, 2, 4, 6]])
        self.tokens = torch.arange(1, 19).reshape(2, 9)

    def test_middle_clamped_to_producer(self):
        self.assertEqual(run.block(self.net), 2)
        lm = self.net.model.language_model
        lm.layers = [None] * 35
        lm.first_kv_shared_layer_idx = 15
        self.assertEqual(run.block(self.net), 14)
        lm.first_kv_shared_layer_idx = 0
        with self.assertRaises(ValueError):
            run.block(self.net)

    def test_delta_exact_positions_and_hook_cleanup(self):
        for ctl in (False, True):
            w = torch.tensor([[0.3, 0.4], [-0.1, 0.8]])
            _, s = run.intervene(self.net, self.tokens, [0, 1], self.where, w, ctl)
            expected = torch.zeros_like(self.net.before)
            for row in range(2):
                for i in range(2):
                    k = 2 * int(ctl) + i
                    expected[row, self.where[row, k]] = w[row] * (-1) ** i * s[row, k]
            torch.testing.assert_close(
                self.net.after - self.net.before, expected, rtol=1e-5, atol=1e-6
            )
            self.assertFalse(self.net.model.language_model.layers[2]._forward_pre_hooks)

    def test_markers_are_token_positions(self):
        text = "A. first\nB. second\nRecord one. Record two.\nTicket\nQ\nAnswer:"
        indices = torch.arange(len(text))[None]

        def tok(s, **kwargs):
            return {
                "input_ids": indices,
                "offset_mapping": [[(i, i + 1) for i in range(len(s))]],
            }

        loc = run.sites(tok, [text], indices)
        self.assertEqual(
            loc.tolist(),
            [[text.index(w) + len(w) - 1 for w in ("first", "second", "one", "two")]],
        )
        with self.assertRaises(ValueError):
            run.sites(tok, [text.replace("Record", "Memo")], indices)

    def test_gradient_with_two_opposite_signs(self):
        z, n, g = run.gradient(self.net, self.tokens, [0, 1], self.where)
        coef = np.array([1.5, 0.5])
        out = run.apply(self.net, self.tokens, [0, 1], self.where, coef, n)
        diff = out[:, 0, 0] - out[:, 0, 1]
        pred = g @ coef / np.linalg.norm(coef)
        np.testing.assert_allclose(
            (diff[:, 0] - diff[:, 1]) / (2 * data.SCALE), pred, atol=5e-4
        )
        np.testing.assert_allclose(out.mean(2)[:, 0], z, atol=1e-4)

    def test_heldout_split_and_placement(self):
        x = data.prepare()
        self.assertEqual(x["prompt"].shape, (96, 2, 2))
        for t in x["prompt"]:
            a, b, c, d = [s.split("\n") for s in t.flat]
            self.assertEqual(a[:4], c[:4])
            self.assertEqual(b[:4], d[:4])
            self.assertEqual(a[0][3:], b[1][3:])
            self.assertEqual(a[1][3:], b[0][3:])
            self.assertNotEqual(a[4], c[4])
        p = x["trainPairs"]
        self.assertTrue(
            np.isfinite(policy.lexical(x["prompt"], policy.labels(p))).all()
        )
        with self.assertRaises(ValueError):
            policy.labels(p % 24)

    def test_linear_decoder_matches_tangent_with_offset(self):
        rng = np.random.default_rng(6890)
        pairs = rng.permutation(48).reshape(24, 2)
        g = rng.standard_normal((96, 2, 2, 10))
        raw = run.learn(g[:48], pairs)
        s = np.zeros((48, 2, 2, 2, 2, 2))
        a = g[48:] @ raw["coef"] * data.SCALE / np.linalg.norm(raw["coef"])
        s[:, :, :, 0, 0, 0] = a
        s[:, :, :, 0, 1, 0] = -a
        raw.update(
            gradient=g,
            signed=s,
            base=np.zeros((96, 2, 2, 2)),
            sites=np.broadcast_to(np.arange(4), (96, 2, 2, 4)),
            ordinaryError=np.zeros(6),
            ordinaryFirst=np.ones(6),
            ordinaryLast=np.ones(6),
        )
        pred, wrong, restored = policy.predict(raw, pairs, np.zeros(48))
        np.testing.assert_allclose(pred[0], pred[1], atol=1e-12)
        np.testing.assert_allclose(pred[0] + wrong, -2 * raw["offset"], atol=1e-12)
        np.testing.assert_array_equal(pred[0], restored)
        raw["ordinaryError"][0] = 0.01
        with self.assertRaises(ValueError):
            policy.predict(raw, pairs, np.zeros(48))

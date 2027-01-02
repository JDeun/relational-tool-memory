"""CPU parity for the first-view classifier and all four inference budgets."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from test_repair_memodayrank_layer import Tail, torch

if torch is not None:
    import rtm_repair_memodayjoule_clock as clock
    from rtm_repair_memodaycontext_sql import candidates, generate


def _run_once(entries, device):
    """Exercise the entry functions without requiring an energy sensor."""
    assert device == "cpu"
    for i in range(4):
        for fn in entries:
            fn(i)
    return {"timedPred": np.array([[fn(i) for fn in entries] for i in range(32)])}


@unittest.skipIf(torch is None, "Requires PyTorch")
class JouleClockTest(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(8607)
        self.tail = Tail(rng)
        self.a, self.b = [self.tail.features(rng, k) for k in (0.7, 1.9)]
        d = self.tail.width
        self.gain = {
            "center": torch.randn(2, d, generator=rng).double(),
            "direct": torch.randn(2 * d, generator=rng).double(),
            "intercept": torch.tensor(-0.25, dtype=torch.float64),
        }

    def test_direct_two_norms_zero_and_intercept(self):
        a, g = self.a, self.gain
        a["h"][0] = g["center"][0].float()
        a["final"][0] = g["center"][1].float()
        g["center"][0, 0] = 0
        a["h"][0, 0] = 0
        a["h"][1] = a["h"][0]
        a["h"][1, 0] = 1e-16
        for n in (1, 8, 128):
            rec = {k: a[k][:n] for k in ("h", "final")}
            margin = clock._direct(rec, g)
            self.assertEqual(margin.shape, (n,))
            self.assertEqual(margin.dtype, torch.float64)
            expected = np.full(n, g["intercept"].item())
            for j, (key, w) in enumerate(
                zip(rec, g["direct"].numpy().reshape(2, -1), strict=True)
            ):
                diff = rec[key].numpy().astype(float) - g["center"][j].numpy()
                norm = np.linalg.norm(diff, axis=1)
                expected += (diff @ w) / np.where(norm > 0, norm, 1) / np.sqrt(2)
            np.testing.assert_allclose(margin.numpy(), expected, rtol=1e-13, atol=1e-13)
            self.assertEqual(margin[0].item(), g["intercept"].item())

    def test_reject_broadcast_or_precision_change(self):
        g = self.gain
        for key, bad in (
            ("direct", g["direct"][:, None]),
            ("intercept", g["intercept"][None]),
            ("center", g["center"].float()),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                clock._direct(self.a, {**g, key: bad})
        with self.assertRaises(ValueError):
            clock._direct({**self.a, "final": self.a["final"][:1]}, g)

    def test_only_selected_rows_read_again_and_paired_readers_differ(self):
        d = self.tail.width
        g = {
            **self.gain,
            "weight": torch.zeros(11, 4 * d + 3, 2, dtype=torch.float64),
            "bias": torch.zeros(11, 2, dtype=torch.float64),
            "ridgeMean": torch.zeros(d, dtype=torch.float64),
            "ridge": torch.ones(d, dtype=torch.float64),
        }
        first = {"internal": torch.zeros(2, d), "linearF": torch.ones(d)}
        both = {
            "rank": torch.zeros(2, d),
            "linearF": torch.ones(d),
            "internal": torch.zeros(8, d),
        }
        means = {"h": torch.zeros(d), "final": torch.zeros(d)}
        public = {
            "prompts": ["Alto keeps terms. Bello resets. Days to Alto?"] * 256,
            "places": [("Alto", "Bello")] * 256,
        }
        ledger = generate(8607, 32)
        ep = {"test_" + k: v for k, v in ledger.items()}
        orders = clock.design()[0]
        pairs = candidates(ledger, ledger["observed"])[orders]

        def collect(tokens):
            rec = self.b if tokens[0, 0] else self.a
            return {k: v[: len(tokens)] for k, v in rec.items()}

        def tok(text, add_special_tokens):
            return SimpleNamespace(input_ids=[int(text.startswith("Other Region"))])

        self.tail.collect = collect
        meter = SimpleNamespace(measure=_run_once)
        with patch.dict(sys.modules, {"rtm_repair_memodayjoule_meter": meter}):
            for name, feature in (("qwen", "h"), ("gemma", "final")):
                out = clock.benchmark(
                    self.tail,
                    tok,
                    public,
                    ep,
                    first,
                    means,
                    both,
                    means,
                    "cpu",
                    g,
                    name,
                )
                np.testing.assert_array_equal(out["secondCount"], [72, 72, 0, 288])
                self.assertEqual(out["calls"], 2304)
                np.testing.assert_array_equal(out["timedOrder"], orders)
                np.testing.assert_array_equal(
                    out["tokenCount"], np.tile([10, 10, 8, 16], (32, 1))
                )
                np.testing.assert_array_equal(
                    out["forwards"], np.tile([2, 2, 1, 2], (32, 1))
                )
                masks = out["timedMask"]
                self.assertTrue(masks[:, :2, :2].all())
                self.assertFalse(masks[:, :2, 2:].any())
                self.assertFalse(masks[:, 2].any())
                self.assertTrue(masks[:, 3].all())
                single = clock._direct(self.a, g)[:8]
                dual = (self.a[feature][:8] - self.b[feature][:8]).sum(-1)
                for arm, margin in ((2, single), (3, dual)):
                    expected = np.where(
                        margin.numpy() >= 0, pairs[:, :, 0], pairs[:, :, 1]
                    )
                    np.testing.assert_array_equal(out["timedPred"][:, arm], expected)

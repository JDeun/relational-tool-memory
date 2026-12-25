"""Synthetic equivalence checks for the CPU-only lean paired prefill."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_compact import Compact
    from rtm_repair_memodaydory_lean_model import LeanMixin
    from rtm_repair_memodaydory_recall_model import MODES, Recall
    from test_repair_memodaydory_compact import toy
    from test_repair_memodaydory_holdback_model import model
    from test_repair_memodaydory_isolate_model import batch

    class Lean(LeanMixin, Recall):
        pass


@unittest.skipIf(torch is None, "requires torch")
class LeanPairs(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        self.ids, self.loc = batch()

    def cleared(self, net):
        self.assertFalse(net._active)
        for key in (
            "_encoded",
            "_ids",
            "_marks",
            "_restore",
            "gather",
            "_pad",
            "_snapshot",
            "_shared",
            "_recall_trace",
            "_recall_request",
            "_bank",
        ):
            self.assertIsNone(getattr(net, key), key)

    def test_all_recall_modes(self):
        for dtype in (torch.float32, torch.float64):
            small, _, _ = model(dtype)
            old = Recall(small.c, small.w)
            new = Lean(small.c, small.w)
            w = torch.linspace(-0.1, 0.1, 18, dtype=dtype)
            w[-1] = 0.75
            for mode in MODES:
                with self.subTest(dtype=dtype, mode=mode):
                    weight = None if mode in ("base", "rule") else w
                    args = self.ids, self.loc, weight, mode
                    expected = old.recall(*args)
                    actual = new.recall(*args)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    if mode == "learned":
                        self.assertTrue(actual[2].any())
                    self.cleared(new)

    def test_private_rows_and_full_sequence(self):
        class Logged(LeanMixin, Compact):
            def linear(self, name, x):
                if name.startswith("model.layers.2.mixer."):
                    self.shapes.append(tuple(x.shape))
                return super().linear(name, x)

        for dtype in (torch.float32, torch.float64):
            for width in (1, 4):
                cfg, w, _ = toy(dtype)
                for key in tuple(w):
                    if key.endswith("conv1d.weight"):
                        w[key] = w[key][:, :, :width]
                    if key.endswith(("mixer.up_proj.weight", "mixer.down_proj.weight")):
                        w[key[:-6] + "bias"] = (
                            torch.arange(w[key].size(0), dtype=dtype) / 8
                        )
                new = Logged(cfg, w)
                new.shapes = []
                old = Compact(cfg, w)
                with self.subTest(dtype=dtype, width=width):

                    def forward(net):
                        enc = net.encode(net.prepare(self.ids, self.loc))
                        before = enc.clone()
                        state = enc.clone()
                        state[core.positions(self.loc)[:2]] += 0.125
                        out = net.finish(enc, 1, state)
                        self.assertTrue(torch.equal(enc, before))
                        return enc, out

                    torch.testing.assert_close(
                        forward(new), forward(old), rtol=0, atol=0
                    )
                    self.assertLess(new.n_unique, new.n_valid)
                    self.assertLess(new.n_valid, new.n_trimmed)
                    self.assertEqual(
                        new.shapes, [(new.n_unique, 8), (new.n_unique, 13)]
                    )

    def test_failure_cleanup_and_retry(self):
        small, _, _ = model(torch.float32)
        new = Lean(small.c, small.w)
        args = self.ids, self.loc, None, "base"
        with (
            patch.object(new, "gdp", side_effect=RuntimeError("test GDP failure")),
            self.assertRaisesRegex(RuntimeError, "test GDP failure"),
        ):
            new.recall(*args)
        self.cleared(new)
        enc = new.encode(new.prepare(self.ids, self.loc))
        bad = enc.clone()
        bad[1, 0, 0] += 1
        with self.assertRaisesRegex(ValueError, "shared prefix"):
            new.finish(enc, 1, bad)
        self.cleared(new)
        old = Recall(small.c, small.w)
        torch.testing.assert_close(new.recall(*args), old.recall(*args), rtol=0, atol=0)
        self.cleared(new)

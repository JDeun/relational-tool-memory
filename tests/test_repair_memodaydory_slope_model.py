"""Synthetic full-sequence and finite-difference checks for Dory endpoint slopes."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_slope_model as slope
    from rtm_repair_memodaydory_bridge_model import Bridge
    from rtm_repair_memodaydory_model import Dory, recurrent
    from test_repair_memodaydory_isolate_model import batch
    from test_repair_memodaydory_suffix_model import readers


def make(dtype, end):
    base, _, _ = readers(dtype, end)
    return slope.Slope(base.c, base.w)


def independent(net, ids, loc, change):
    """All 52 layers, untrimmed sequences, serial GDP and full vocabulary logits."""
    rows = torch.arange(len(ids))
    last = loc[:, 0]

    class Perturbed(Dory):
        def layer(self, x, j, cond=None):
            result = super().layer(x, j, cond)
            if j == 42:
                result[rows, last] += change
            return result

    with torch.no_grad():
        full = Perturbed(net.c, net.w, backend=recurrent)
        logits = full.logits(ids, 1)[rows, last]
        return logits[:, core.YN[0]] - logits[:, core.YN[1]]


@unittest.skipIf(torch is None, "requires torch")
class SlopeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        self.ids, self.loc = batch()

    def assert_clean(self, net):
        self.assertFalse(net._active)
        for key in (
            "_slope_capture",
            "_encoded",
            "_recall_request",
            "_recall_trace",
            "_bridge_request",
            "_bridge_trace",
            "_marks",
            "_ids",
            "_snapshot",
            "_restore",
            "_pad",
            "_shared",
            "gather",
            "expand",
            "prefix",
        ):
            self.assertIsNone(getattr(net, key), key)

    def test_original_and_dense_replay(self):
        for dtype, tol in ((torch.float32, 2e-5), (torch.float64, 1e-12)):
            for end in (6, 42, 43, 48, 50):
                with self.subTest(dtype=dtype, end=end):
                    net = make(dtype, end)
                    bridge = Bridge(net.c, net.w)
                    score, original_h, *_ = bridge.recall(
                        self.ids, self.loc, None, "base"
                    )
                    with torch.inference_mode():
                        h, baseline, replay, slope42 = net.slope(self.ids, self.loc)
                    self.assert_clean(net)
                    self.assertEqual(h.shape, (8, 8))
                    self.assertEqual(slope42.shape, h.shape)
                    self.assertEqual(baseline.shape, (8,))
                    self.assertEqual(replay.shape, (8,))
                    for a in (h, baseline, replay, slope42):
                        self.assertFalse(a.requires_grad)
                        self.assertIsNone(a.grad_fn)
                        self.assertEqual(a.device.type, "cpu")
                        self.assertEqual(a.dtype, dtype)
                        self.assertTrue(torch.isfinite(a).all())
                    self.assertTrue(torch.equal(h, original_h))
                    self.assertTrue(torch.equal(score, baseline))
                    torch.testing.assert_close(replay, score, rtol=tol, atol=tol)
                    self.assertTrue((slope42.norm(dim=-1) > 0).all())

    def test_directional_derivatives_against_full_network(self):
        rng = torch.Generator(device="cpu").manual_seed(326)
        directions = torch.randn(2, 8, 8, dtype=torch.float64, generator=rng)
        directions[1, 1:] = 0  # Also test that one endpoint cannot affect any other.
        eps = 1e-5
        for end in (6, 43, 48):
            net = make(torch.float64, end)
            _, _, replay, grad = net.slope(self.ids, self.loc)
            for direction in directions:
                plus = independent(net, self.ids, self.loc, eps * direction)
                minus = independent(net, self.ids, self.loc, -eps * direction)
                derivative = (plus - minus) / (2 * eps)
                torch.testing.assert_close(
                    derivative, (grad * direction).sum(-1), atol=2e-8, rtol=2e-6
                )
                torch.testing.assert_close(
                    (plus + minus) / 2, replay, atol=1e-8, rtol=1e-8
                )

    def test_chunks_frozen_weights_and_causality(self):
        net = make(torch.float64, 48)
        for key in (
            "model.layers.46.mixer.k_proj.weight",
            "lm_head.weight",
            "model.state_update.proj.weight",
        ):
            net.w[key] = net.w[key].clone().requires_grad_()
        before = self.ids.clone(), self.loc.clone()
        with patch.object(
            torch.autograd, "grad", wraps=torch.autograd.grad
        ) as backward:
            expected = net.slope(self.ids, self.loc)
        self.assertEqual(backward.call_count, 4)
        for call in backward.call_args_list:
            endpoint = call.args[1]
            self.assertTrue(endpoint.is_leaf and endpoint.requires_grad)
            self.assertEqual(endpoint.shape, (2, 8))
        self.assertTrue(all(t.grad is None for t in net.w.values()))
        self.assertTrue(
            torch.equal(self.ids, before[0]) and torch.equal(self.loc, before[1])
        )
        padded = torch.nn.functional.pad(self.ids, (0, 11))
        for a, b in zip(net.slope(padded, self.loc), expected, strict=True):
            self.assertTrue(torch.equal(a, b))
        # Break prefix sharing with the partner, and replace every other row.
        altered = self.ids.clone()
        altered[1:, 0] = torch.arange(20, 27)
        for a, b in zip(net.slope(altered, self.loc), expected, strict=True):
            torch.testing.assert_close(a[0], b[0], rtol=1e-12, atol=1e-12)

    def test_exception_cleanup_and_reentry(self):
        net = make(torch.float64, 43)
        expected = net.slope(self.ids, self.loc)
        layer = net.layer

        def fail(x, j, cond=None):
            if j == 44:
                raise RuntimeError("after capture")
            return layer(x, j, cond)

        with (
            patch.object(net, "layer", fail),
            self.assertRaisesRegex(RuntimeError, "after capture"),
        ):
            net.slope(self.ids, self.loc)
        self.assert_clean(net)
        with (
            patch.object(slope, "_pair", side_effect=RuntimeError("dense failure")),
            self.assertRaisesRegex(RuntimeError, "dense failure"),
        ):
            net.slope(self.ids, self.loc)
        self.assert_clean(net)
        with (
            patch.object(
                slope, "_pair", side_effect=lambda *_: net.slope(self.ids, self.loc)
            ),
            self.assertRaisesRegex(RuntimeError, "Overlapping"),
        ):
            net.slope(self.ids, self.loc)
        self.assert_clean(net)
        with self.assertRaises(ValueError):
            net.slope(self.ids[:-1], self.loc[:-1])
        self.assert_clean(net)
        for a, b in zip(net.slope(self.ids, self.loc), expected, strict=True):
            self.assertTrue(torch.equal(a, b))

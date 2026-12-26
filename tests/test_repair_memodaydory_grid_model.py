"""Count and compare shortened paths on a synthetic 52-layer Dory fixture."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_grid_model import Grid
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_row_model import PackedLast
    from rtm_repair_memodaydory_site_model import Sites

LAYERS = (11, 16, 19, 20, 22, 25, 27, 31, 42)
NAMES = (
    "positive",
    "reverse",
    "erase",
    "reapply",
    "single",
    "corrected",
    "plus",
    "minus",
)


@unittest.skipIf(torch is None, "requires torch")
class GridTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        cfg, w, self.ids, self.loc, _ = fixture(torch.float32, 989073)
        self.net = Grid(cfg, w, chunk=2)
        self.ref = Sites(cfg, w, chunk=2)

    def same(self, a, b):
        self.assertEqual(a.shape, b.shape)
        self.assertEqual(a.dtype, torch.float32)
        self.assertTrue(
            torch.equal(
                a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
            )
        )

    def clean(self):
        self.assertFalse(self.net._active)
        for key in (
            "_grid_request",
            "_branch_request",
            "_recall_request",
            "_recall_trace",
            "_ids",
            "_marks",
            "_encoded",
            "gather",
            "expand",
            "_snapshot",
            "_restore",
            "_shared",
            "_pad",
        ):
            self.assertIsNone(getattr(self.net, key), key)

    def test_training_stops_at_twenty(self):
        net = self.net
        with (
            patch.object(net, "layer", wraps=net.layer) as layers,
            patch.object(net, "conditions", wraps=net.conditions) as cond,
        ):
            triple = net.training(self.ids, self.loc)
        self.clean()
        self.assertEqual([c.args[1] for c in layers.call_args_list], list(range(21)))
        cond.assert_called_once_with(1)
        condition = net.conditions(1)[0]
        for call in layers.call_args_list[14:]:
            self.same(call.args[2], condition)
        _, trace = self.ref.sites(self.ids, self.loc, LAYERS)
        for k, v in zip((11, 19, 20), triple, strict=True):
            self.same(v, trace[k])

    def test_audit_and_deployment(self):
        net = self.net
        base, trace = self.ref.sites(self.ids, self.loc, LAYERS)
        condition = net.conditions(1)[0]
        h19 = trace[19]
        step = 0.125 * h19.roll(1, dims=1).tanh()
        predictions = {
            name: h19 + scale * step
            for name, scale in zip(
                NAMES, (1, -1, 0, 1, 0.3, 0.6, 1.2, -1.2), strict=True
            )
        }
        old = 0.1 * trace[42].tanh()
        visits = []
        layer = PackedLast.layer

        def track(model, x, j, cond=None):
            visits.append(j)
            return layer(model, x, j, cond)

        def route(h):
            self.assertEqual(visits, list(range(12)))
            self.same(h, trace[11])
            h.fill_(float("nan"))
            return predictions

        def legacy(h):
            self.same(h, trace[42])
            h.zero_()
            return old

        with (
            patch.object(PackedLast, "layer", track),
            patch.object(net, "_inputs_at", wraps=net._inputs_at) as inputs,
            patch.object(net, "conditions", wraps=net.conditions) as cond,
        ):
            result = net.audit(self.ids, self.loc, route, legacy)
        self.clean()
        self.assertEqual(visits, list(range(43)) + list(range(43, 52)) * 3)
        self.assertEqual([c.args for c in cond.call_args_list], [(1,), (1,)])
        routed = [c for c in inputs.call_args_list if c.args[0] == 20]
        self.assertEqual(len(routed), 8)
        for name, call in zip(NAMES, routed, strict=True):
            self.same(call.args[1], predictions[name])
            self.same(call.args[2], condition)
        for j, h in trace.items():
            self.same(result[f"h{j}"], h)
        self.same(result["margin"], base)
        self.same(result["zeroMargin"], base)
        self.same(result["legacyDelta"], old)
        self.same(result["reapply"], result["positive"])
        old_margin, _ = self.ref.sites(self.ids, self.loc, (42,), lambda j, h: old)
        self.same(result["legacyMargin"], old_margin)
        for name, target in predictions.items():
            # Full independent layer-20 computation: replace the layer-19
            # endpoints via the additive Sites API, retaining all other tokens.
            _, alt = self.ref.sites(
                self.ids,
                self.loc,
                (19, 20),
                lambda j, h, target=target: target - h if j == 19 else None,
            )
            torch.testing.assert_close(result[name], alt[20], rtol=2e-5, atol=2e-5)
        visits.clear()

        def single(h):
            return route(h)["positive"]

        with (
            patch.object(PackedLast, "layer", track),
            patch.object(net, "_inputs_at", wraps=net._inputs_at) as inputs,
            patch.object(net, "conditions", wraps=net.conditions) as cond,
        ):
            deployed = net.deploy(self.ids, self.loc, single)
        self.clean()
        self.assertEqual(visits, list(range(12)))
        cond.assert_called_once_with(1)
        self.assertEqual(inputs.call_count, 1)
        j, h, actual_condition = inputs.call_args.args
        self.assertEqual(j, 20)
        self.same(h, predictions["positive"])
        self.same(actual_condition, condition)
        self.same(deployed, result["positive"])

    def test_cleanup_after_failure_or_reentry(self):
        ids, loc = self.ids, self.loc

        def nested(h):
            return self.net.training(ids, loc)

        with self.assertRaisesRegex(RuntimeError, "Overlapping"):
            self.net.audit(ids, loc, nested, torch.zeros_like)
        self.clean()
        with self.assertRaisesRegex(RuntimeError, "Overlapping"):
            self.net.deploy(ids, loc, nested)
        self.clean()
        for bad in (
            lambda h: h.double(),
            lambda h: h[1:],
            lambda h: h.fill_(float("nan")),
        ):
            with self.assertRaises(ValueError):
                self.net.deploy(ids, loc, bad)
            self.clean()
        with self.assertRaises(ValueError):
            self.net.audit(ids, loc, lambda h: {}, torch.zeros_like)
        self.clean()
        with (
            patch.object(
                self.net, "layer", side_effect=RuntimeError("synthetic failure")
            ),
            self.assertRaisesRegex(RuntimeError, "synthetic failure"),
        ):
            self.net.training(ids, loc)
        self.clean()
        out = self.net.deploy(ids, loc, torch.zeros_like)
        self.assertTrue(torch.isfinite(out).all())
        self.clean()

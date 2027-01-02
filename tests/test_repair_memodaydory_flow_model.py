"""Toy layer-42 checks with independent dense continuation."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_flow_model import Flow
    from rtm_repair_memodaydory_shadow_model import Shadow
    from test_repair_memodaydory_slope_write import dense, make


def toy(dtype, end=6):
    net, (ids, loc, *heads) = make(dtype, end)
    heads[0][-1] = -0.125
    heads[1][-1] = 0.125
    return Flow(net.c, net.w), ids, loc, heads


@unittest.skipIf(torch is None, "requires torch")
class TestFlow(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))

    def test_weak_bounds_reverse_and_controls(self):
        for dtype, tol in ((torch.float64, 1e-12), (torch.float32, 2e-5)):
            net, ids, loc, heads = toy(dtype)
            _, theta, vector, direct, mean = heads
            theta[:-1] = vector * 0.04
            learned = net.flow(ids, loc, heads, "learned")
            self.assertTrue(learned["pending"].all())
            self.assertFalse(learned["gate"].any())
            self.assertTrue((learned["soft"] == -0.0625).all())
            h = learned["h"]
            amp = 0.05 * h.norm(dim=1).reshape(4, 2).amin(1).repeat_interleave(2) / 16
            delta = amp[:, None] * vector
            for mode, sign in (("learned", 1), ("reverse", -1)):
                log = net.flow(ids, loc, heads, mode)
                torch.testing.assert_close(log["delta"], sign * delta)
                torch.testing.assert_close(log["post"], h + sign * delta)
                expected = dense(net, ids, loc, sign * delta)
                torch.testing.assert_close(log["final"], expected, rtol=tol, atol=tol)
            base = net.recall(ids, loc, None, "base")[0]
            for mode, change in (
                ("scalar", torch.zeros_like(amp)),
                ("average", amp * mean),
                ("proxy", amp * ((h @ direct) / h.norm(dim=1))),
            ):
                log = net.flow(ids, loc, heads, mode)
                self.assertFalse(log["delta"].any())
                self.assertTrue(torch.equal(log["post"], h))
                self.assertTrue(torch.equal(log["tail"], base))
                torch.testing.assert_close(
                    log["score"], learned["score"], rtol=tol, atol=tol
                )
                torch.testing.assert_close(log["change"], change, rtol=tol, atol=tol)
                torch.testing.assert_close(
                    log["final"], base + change, rtol=tol, atol=tol
                )

    def test_full_ignores_cutoff_and_erase_restores(self):
        net, ids, loc, heads = toy(torch.float64, end=48)
        heads[1][-1] = 0.25
        with patch.object(net, "layer", wraps=net.layer) as layer:
            learned = net.flow(ids, loc, heads, "learned")
            self.assertEqual([c.args[1] for c in layer.call_args_list], list(range(43)))
        self.assertTrue(learned["strong"].all())
        full = net.flow(ids, loc, heads, "full")
        for k in ("score", "post", "delta", "amplitude", "raw", "soft", "gate"):
            self.assertTrue(torch.equal(full[k], learned[k]))
        self.assertFalse(full["strong"].any() or full["sent"].any())
        self.assertTrue(full["pending"].all())
        self.assertTrue(torch.equal(full["bits"], full["tail"] > 0))
        torch.testing.assert_close(
            full["tail"], dense(net, ids, loc, full["delta"]), rtol=1e-12, atol=1e-12
        )
        erased = net.flow(ids, loc, heads, "erase")
        for key in ("delta", "amplitude", "soft", "gate", "raw"):
            self.assertFalse(erased[key].any())
        self.assertTrue(torch.equal(erased["post"], erased["h"]))
        torch.testing.assert_close(
            net.flow(ids, loc, heads, "learned"), learned, rtol=0, atol=0
        )

    def test_weak_direction_cannot_authorize_transfer(self):
        net, ids, loc, heads = toy(torch.float64)
        h = net.recall(ids, loc, None, "base")[1]
        u = torch.nn.functional.normalize(h, dim=1)
        # Separate the first pair with the displacement orthogonal to the read.
        direction = u[0] - u[1]
        heads[1][:-1] = 0.48 * direction / direction.square().sum()
        heads[1][-1] = 0.25
        heads[2] = torch.nn.functional.normalize(u[0] + u[1], dim=0)
        for raw in (0.125, 0.25, 1.5):
            heads[0][-1] = raw
            log = net.flow(ids, loc, heads, "learned")
            self.assertEqual(log["strong"][:2].tolist(), [True, False])
            self.assertEqual(bool(log["sent"][1]), raw >= 0.25)
            self.assertEqual(bool(log["pending"][1]), raw < 0.25)
            self.assertTrue(
                (log["soft"] == (0.0625 if raw < 0.25 else min(raw, 1))).all()
            )
            self.assertGreater(log["amplitude"][0], 0)
            self.assertEqual(log["amplitude"][1], -log["amplitude"][0])
            if raw >= 0.25:
                self.assertFalse(log["bits"][1])
                self.assertEqual(log["final"][1], 0)

    def test_frozen_paths_and_cleanup(self):
        net, ids, loc, heads = toy(torch.float32)
        ref = Shadow(net.c, net.w)
        with self.assertRaises(ValueError):
            net.flow(ids, loc, heads, "invalid")
        with (
            patch.object(core, "margin", side_effect=RuntimeError("abort")),
            self.assertRaisesRegex(RuntimeError, "abort"),
        ):
            net.flow(ids, loc, heads, "learned")
        self.assertFalse(net._watch or net._active)
        for name in (
            "_flow_request",
            "_writer_request",
            "_writer_trace",
            "_recall_request",
            "_recall_trace",
            "_marks",
            "_post",
        ):
            self.assertIsNone(getattr(net, name))
        hard = net.flow(ids, loc, heads, "hard")
        self.assertTrue(torch.equal(hard.pop("soft"), hard["gate"]))
        torch.testing.assert_close(
            hard, ref.compare(ids, loc, heads, "learned"), rtol=0, atol=0
        )
        for method, args in (
            ("recall", (heads[0], "direct")),
            ("write", (*heads, "learned")),
            ("bridge", (*heads[:2], "plain")),
        ):
            actual = getattr(net, method)(ids, loc, *args)
            expected = getattr(ref, method)(ids, loc, *args)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

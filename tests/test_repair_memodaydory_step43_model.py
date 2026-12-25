"""Unregistered synthetic cases only, with different routing thresholds."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_step43_cost import analyze
    from rtm_repair_memodaydory_step43_dense import dense
    from rtm_repair_memodaydory_step43_model import MODES, Step43


@unittest.skipIf(torch is None, "requires torch")
class Step43Run(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))

    def test_threshold_and_reuse(self):
        cfg, w, ids, loc, heads = fixture(torch.float64, 172)
        net = Step43(cfg, w)
        r, theta, *_ = heads
        r.zero_()
        r[-1] = -0.15
        theta.zero_()
        theta[-1] = 0.25
        with patch.object(net, "_mlp43", wraps=net._mlp43) as spy:
            early = net.step43(ids, loc, heads, "write43")
            self.assertTrue(early["strong"].all())
            self.assertFalse(early["first"].any())
            self.assertFalse(spy.called)
        theta[-1] = 0.125
        for mode in MODES:
            results = net.step43(ids, loc, heads, mode)
            self.assertTrue(results["pending"].all())
            self.assertFalse(results["sent43"].any())
            reuse = results["reuse"].sum().item()
            self.assertEqual(
                reuse,
                8 if mode in {"write43", "reverse43", "plain43", "erase43"} else 0,
            )
            self.check_cost(ids, loc, mode, results)
        self.assertFalse(net._active)
        self.assertIsNone(net._step_request)

    def check_cost(self, ids, loc, mode, data):
        info = analyze(
            ids.numpy(),
            loc.numpy(),
            *(data[k].numpy() for k in ("first", "pending", "reuse")),
        )
        split = mode.endswith("43")
        self.assertEqual(
            data["projections"].item(), info["projections" if split else "before"]
        )
        self.assertEqual(
            data["launches"].item(),
            info["launches"] if split else int(info["before"] > 0),
        )

    def test_complete_dense(self):
        for dtype, eps in ((torch.float32, 2e-5), (torch.float64, 1e-12)):
            cfg, w, ids, loc, heads = fixture(dtype, 44)
            net = Step43(cfg, w)
            ref = dense(cfg, w, ids, loc, heads)
            for mode in MODES:
                data = net.step43(ids, loc, heads, mode)
                self.check_cost(ids, loc, mode, data)
                family = (
                    "write"
                    if mode in ("write43", "write42")
                    else "reverse"
                    if mode == "reverse43"
                    else "plain"
                )
                mask = data["pending"]
                torch.testing.assert_close(
                    data["tail"][mask], ref[family + "Final"][mask], rtol=eps, atol=eps
                )
                if mode.endswith("43"):
                    read = "write" if mode in ("virtual43", "proxy43") else family
                    first = data["first"]
                    torch.testing.assert_close(
                        data["preview"][first],
                        ref[read + "43"][first],
                        rtol=eps,
                        atol=eps,
                    )

    def test_guard_and_cleanup(self):
        cfg, w, ids, loc, heads = fixture(torch.float64, 165)
        net = Step43(cfg, w)
        heads[1].zero_()
        with (
            patch.object(net, "_mlp43", side_effect=ArithmeticError("stop")),
            self.assertRaisesRegex(ArithmeticError, "stop"),
        ):
            net.step43(ids, loc, heads, "write43")
        self.assertIsNone(net._step_request)
        self.assertIsNone(net._recall_trace)
        self.assertFalse(net._active)
        net.step43(ids, loc, heads, "write43")
        for bad in (42, "wrong"):
            with self.assertRaises(ValueError):
                net.step43(ids, loc, heads, bad)
        net.end = 43
        with self.assertRaises(ValueError):
            net.step43(ids, loc, heads, "write43")
        net.end = 38
        cfg["layer_types"][43] = "full_attention"
        with self.assertRaises(ValueError):
            net.step43(ids, loc, heads, "write43")

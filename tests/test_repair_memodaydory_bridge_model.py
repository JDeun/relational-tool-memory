"""Synthetic directional writes with matched pre-write and readout controls."""

import unittest
from contextlib import nullcontext
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_bridge_model as bridge
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_suffix_phase as phase
    from rtm_repair_memodaydory_recall_model import features
    from test_repair_memodaydory_isolate_model import batch
    from test_repair_memodaydory_suffix_model import readers


def orientation(h, targets):
    # The two identical sequences at rows 2 and 3 share one probe value.
    x = h[[0, 1, 2, 4, 5, 6, 7]]
    phi = torch.cat((x / x.norm(dim=1, keepdim=True), torch.ones_like(x[:, :1])), dim=1)
    return torch.linalg.lstsq(phi, h.new_tensor(targets), driver="gelsd").solution


@unittest.skipIf(torch is None, "requires torch")
class BridgeRead(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        self.ids, self.loc = batch()

    def setup_reader(self, end=43):
        old, _, w = readers(torch.float64, end)
        net = bridge.Bridge(old.c, old.w)
        h = old.recall(self.ids, self.loc, None, "base")[1]
        theta = orientation(h, [0.12, -0.17, 0.1, 0.65, -0.05, -0.35, 0.4])
        w.zero_()
        w[-1] = 0.5
        return net, h, w, theta

    def test_same_prewrite_across_modes_and_both_polarities(self):
        for end in (42, 43):
            net, h, w, theta = self.setup_reader(end)
            for sign in (1, -1):
                args = self.ids, self.loc, sign * w, theta
                paths = {name: net.bridge(*args, name) for name in bridge.MODES}
                base = paths["plain"]
                strong, sent = base[1:3]
                self.assertEqual(strong.nonzero().flatten().tolist(), [4, 6, 7])
                self.assertEqual(sent.nonzero().flatten().tolist(), [5])
                self.assertEqual(bool(base[0][5]), sign < 0)
                self.assertTrue(torch.equal(base[6], h))
                for mode, out in paths.items():
                    self.assertEqual(len(out), 11)
                    self.assertIsNone(out[10])
                    self.assertTrue(torch.equal(out[6], h))
                    self.assertTrue(torch.equal(out[1], strong))
                    self.assertTrue(torch.equal(out[3], base[3]))
                    self.assertTrue(
                        (out[5] == (0 if mode == "zero" else sign * 0.5)).all()
                    )
                    if mode in ("orientation", "zero"):
                        self.assertFalse(out[2].any())
                    else:
                        self.assertTrue(torch.equal(out[2], sent))
                        self.assertTrue(
                            torch.equal(out[0][strong | sent], base[0][strong | sent])
                        )
                    stopped = out[1] | out[2]
                    for i in (7, 8, 9):
                        self.assertFalse(out[i][stopped].any())
                    self.assertTrue(torch.equal(out[0][~stopped], out[9][~stopped] > 0))
                self.assertTrue(torch.equal(paths["orientation"][8], paths["zero"][8]))
                polarities = w.new_tensor(
                    [1, -1, 0, 0, 0, 0, 0, 0]
                    if sign > 0
                    else [-1, -1, 1, 1, 0, 0, 0, 0]
                )
                cap = h.norm(dim=1).reshape(4, 2).min(1).values * 0.05
                u = theta[:-1] / theta[:-1].norm()
                expected = (
                    0.5 * cap.repeat_interleave(2)[:, None] * polarities[:, None] * u
                )
                forward = paths["learned"][7]
                torch.testing.assert_close(forward, expected, atol=1e-13, rtol=1e-13)
                self.assertTrue(torch.equal(forward, -paths["reverse"][7]))
                self.assertTrue(forward.any())
                self.assertFalse(paths["legacy"][7][2:].any())
                self.assertTrue(paths["legacy"][7][:2].any())
                self.assertTrue(
                    torch.equal(paths["legacy"][7][0], -paths["legacy"][7][1])
                )
                for name in ("plain", "direct", "contrast", "zero", "orientation"):
                    self.assertFalse(paths[name][7].any())
                for name in ("direct", "contrast"):
                    self.assertTrue(torch.equal(paths[name][8], base[8]))
                torch.testing.assert_close(
                    paths["direct"][9], base[8] + 0.2 * polarities, atol=0, rtol=0
                )

    def test_singletons_never_become_a_pair(self):
        net, h, _, _ = self.setup_reader()
        theta = orientation(h, [0.6, 0.0, 0.6, 0.15, -0.2, 0.7, 0.01])
        g = h.new_tensor([0.0, 0.5, -0.75, 0.0])
        w = torch.linalg.lstsq(features(h), g, driver="gelsd").solution
        args = self.ids, self.loc, w, theta
        base = net.bridge(*args, "plain")
        control = net.bridge(*args, "contrast")
        self.assertEqual(
            (~(control[1] | control[2])).nonzero().flatten().tolist(), [1, 4, 5, 7]
        )
        self.assertTrue(torch.equal(control[8], base[8]))
        raw = base[8]
        expected = raw.clone()
        m, d = (raw[4] + raw[5]) / 2, (raw[4] - raw[5]) / 2
        expected[4] = m + 0.25 * d
        expected[5] = m - 0.25 * d
        torch.testing.assert_close(control[9], expected, atol=1e-13, rtol=1e-13)
        for mode in ("learned", "legacy", "reverse", "direct", "contrast"):
            out = net.bridge(*args, mode)
            self.assertFalse(out[7][[1, 7]].any())
            self.assertTrue(torch.equal(out[9][[1, 7]], raw[[1, 7]]))

    def test_only_selected_endpoints_changed_and_no_leak_from_tail(self):
        net, _, w, theta = self.setup_reader()
        args = self.ids, self.loc, w, theta, "learned"
        seen = []
        layer = phase.PhaseSuffix.layer

        def capture(self, x, j, cond=None):
            out = layer(self, x, j, cond)
            if j == 42:
                seen.append((out.clone(), out))
            return out

        with patch.object(phase.PhaseSuffix, "layer", capture):
            reference = net.bridge(*args)
        self.assertEqual(len(seen), 1)
        before, after = seen[0]
        pos = torch.arange(8), self.loc[:, 0]
        self.assertTrue(torch.equal(before[pos], reference[6]))
        before[pos] += reference[7]
        self.assertTrue(torch.equal(before, after))
        with patch.object(core, "margin", return_value=w.new_full((4,), -99.0)):
            altered = net.bridge(*args)
        torch.testing.assert_close(reference[1:8], altered[1:8], atol=0, rtol=0)
        self.assertTrue(torch.equal(reference[0][4:], altered[0][4:]))
        self.assertFalse(altered[0][:4].any())

    def test_mock_profile_and_zero_vote(self):
        old, _, w = readers(torch.float32)
        net = bridge.Bridge(old.c, old.w)
        theta = w.new_zeros(9)
        w.zero_()
        w[-1] = 0.25
        args = self.ids, self.loc, w, theta, "learned"
        with (
            patch.object(
                phase, "_linux_sampler", return_value=nullcontext(lambda: (80, 100))
            ) as sample,
            patch.object(phase, "perf_counter_ns", side_effect=range(20)),
        ):
            ordinary = net.bridge(*args)
            sample.assert_not_called()
            profiled = net.bridge(*args, profile=True)
            torch.testing.assert_close(profiled[:10], ordinary[:10], atol=0, rtol=0)
            self.assertFalse(ordinary[7].any())
            self.assertEqual(profiled[-1]["returned"]["rows"], 8)
            theta[-1] = -0.25
            with patch.object(core, "margin", side_effect=AssertionError):
                all_strong = net.bridge(*args, profile=True)
            self.assertTrue(all_strong[1].all())
            self.assertFalse(all_strong[0].any())
            self.assertFalse(all_strong[8].any())
            self.assertNotIn("tail", all_strong[-1])
            self.assertEqual(all_strong[-1]["returned"]["rows"], 0)

    def test_bad_inputs_reentry_and_cleanup(self):
        net, _, w, theta = self.setup_reader()
        args = self.ids, self.loc, w, theta, "direct"
        expected = net.bridge(*args)
        for invalid in (
            (w, theta, "bad"),
            (w[:-1], theta, "zero"),
            (w * torch.nan, theta, "zero"),
            (w.float(), theta, "plain"),
            (w, theta.to("meta"), "learned"),
            (w, theta.to_sparse(), "legacy"),
            (w, theta[:-1], "direct"),
            (w, theta * torch.inf, "orientation"),
        ):
            with self.assertRaises(ValueError):
                net.bridge(self.ids, self.loc, *invalid)
        with self.assertRaises(ValueError):
            net.bridge(*args, profile=1)
        with (
            patch.object(bridge, "_early", side_effect=lambda *_: net.bridge(*args)),
            self.assertRaisesRegex(RuntimeError, "Reentrant"),
        ):
            net.bridge(*args)
        with (
            patch.object(
                phase, "_linux_sampler", return_value=nullcontext(lambda: (10, 20))
            ),
            patch.object(phase, "perf_counter_ns", return_value=0),
            patch.object(core, "margin", side_effect=ArithmeticError),
            self.assertRaises(ArithmeticError),
        ):
            net.bridge(*args, profile=True)
        for name in (
            "_bridge_request",
            "_bridge_trace",
            "_phase_trace",
            "_recall_request",
            "_recall_trace",
            "_marks",
            "_encoded",
        ):
            self.assertIsNone(getattr(net, name))
        self.assertFalse(net._active)
        torch.testing.assert_close(net.bridge(*args), expected, rtol=0, atol=0)

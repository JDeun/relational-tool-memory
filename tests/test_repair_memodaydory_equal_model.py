"""Synthetic 52-layer checks for the measurement equality gate."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_equal_model import Equal
    from test_repair_memodaydory_holdback_model import model
    from test_repair_memodaydory_isolate_model import batch


def setup(dtype):
    original, w, bounded = model(dtype)
    return (
        original,
        Equal(original.c, original.w),
        {
            "immediate": w,
            "late": w,
            "plain": None,
            "readout": w,
            "tailPlain": None,
            "tailBound": bounded,
        },
    )


@unittest.skipIf(torch is None, "requires torch")
class EqualWrite(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        self.args = batch()
        self.mask = torch.tensor([True, True, False, False])

    def test_frozen_controls_and_mixed_gate(self):
        for dtype in (torch.float32, torch.float64):
            old, net, paths = setup(dtype)
            off = torch.zeros_like(self.mask)
            rows = self.mask.repeat_interleave(2)
            memory = old.holdback(*self.args, "late", paths["late"])
            tail = old.holdback(*self.args, "tailPlain")
            for policy, w in paths.items():
                with self.subTest(dtype=dtype, policy=policy):
                    if policy in ("immediate", "plain", "readout"):
                        mode = "gated" if policy == "immediate" else policy
                        states = tail[3] if w is None else memory[3]
                        ref = (*old.isolate(*self.args, mode, w), states)
                    else:
                        ref = old.holdback(*self.args, policy, w)
                    args = *self.args, policy, w
                    torch.testing.assert_close(
                        net.equal(*args, off), ref, rtol=0, atol=0
                    )
                    mixed = net.equal(*args, self.mask)
                    for a, b in zip(mixed, ref, strict=True):
                        torch.testing.assert_close(a[~rows], b[~rows], atol=0, rtol=0)
                    _, delta, diag, h = mixed
                    torch.testing.assert_close(h, ref[3], atol=0, rtol=0)
                    torch.testing.assert_close(
                        diag[:, [0, 2, 3]], ref[2][:, [0, 2, 3]], atol=0, rtol=0
                    )
                    self.assertTrue((diag[rows, 1] == -1).all())
                    self.assertTrue((diag[:, 2:] >= 0).all())
                    for i in (0, 2):
                        a, b = h[i : i + 2]
                        diff = (a - b) / 2
                        cap = 0.05 * min(float(a.norm()), float(b.norm()))
                        length = float(diff.norm())
                        z = -diff * min(1, cap / max(length, 1e-30))
                        torch.testing.assert_close(delta[i], z)
                        torch.testing.assert_close(delta[i + 1], -z)
                        self.assertLessEqual(
                            float((a + z - (b - z)).norm()), 2 * length
                        )
                        used = float(z.norm())
                        expect = h.new_tensor(
                            [cap, length, used, used / max(cap, 1e-30)]
                        )
                        torch.testing.assert_close(
                            diag[i : i + 2, 2:], expect.expand(2, -1)
                        )

    def test_exact_injection_site_and_direct_terms(self):
        old, net, paths = setup(torch.float64)
        snapshots = {}
        original = net.layer
        pos = torch.arange(8), self.args[1][:, 0]

        def layer(x, j, cond=None):
            out = original(x, j, cond)
            if j >= 42:
                snapshots[j] = out.clone()
            return out

        with patch.object(net, "layer", side_effect=layer) as layers:
            base = net.isolate(*self.args, "base")[0]
            plain = snapshots.copy()
            net.isolate(*self.args, "memory", paths["immediate"])
            memory = snapshots.copy()
            bound = old.isolate(*self.args, "boundedX", paths["tailBound"])[0]
            for policy, w in paths.items():
                with self.subTest(policy=policy):
                    layers.reset_mock()
                    scores, delta, _, h42 = net.equal(*self.args, policy, w, self.mask)
                    self.assertEqual(
                        [c.args[1] for c in layers.call_args_list], list(range(52))
                    )
                    before = (
                        memory if policy in ("immediate", "late", "readout") else plain
                    )
                    torch.testing.assert_close(h42, before[42][pos], rtol=0, atol=0)
                    at = {"immediate": 42, "plain": 42, "late": 50}.get(policy, 52)
                    for j in range(42, at):
                        torch.testing.assert_close(
                            snapshots[j], before[j], rtol=0, atol=0
                        )
                    if at < 52:
                        expected = before[at].clone()
                        expected[pos] += delta
                        torch.testing.assert_close(
                            snapshots[at], expected, rtol=0, atol=0
                        )
                    else:
                        h = before[51][pos] + delta
                        rms = (
                            h.square().mean(1, keepdim=True) + net.c["rms_norm_eps"]
                        ).sqrt()
                        logits = (h / rms * net.w["model.norm_f.weight"]) @ net.w[
                            "lm_head.weight"
                        ][[1, 2]].T
                        expected = logits[:, 0] - logits[:, 1]
                        if policy == "tailBound":
                            expected += bound - base
                        torch.testing.assert_close(
                            scores, expected, rtol=1e-10, atol=1e-10
                        )

    def test_zero_probe_gap_still_contracts_distinct_states(self):
        _, net, _ = setup(torch.float64)
        head = net.w["lm_head.weight"]
        head[2].copy_(head[1])
        _, delta, diag, h = net.equal(*self.args, "plain", None, self.mask)
        self.assertTrue((diag[:, 0] == 0).all())
        self.assertTrue((diag[:4, 1] == -1).all())
        self.assertTrue((diag[4:, 1] == 0).all())
        self.assertGreater(float((h[0] - h[1]).norm()), 0)
        self.assertGreater(float(delta[0].norm()), 0)
        self.assertTrue((delta[2:] == 0).all())

    def test_failure_cleanup_and_reentry(self):
        _, net, paths = setup(torch.float64)
        args = *self.args, "immediate", paths["immediate"], self.mask
        initial = net.equal(*args)
        baseline = net.holdback(*self.args, "tailPlain")
        with (
            patch.object(net, "_probe", side_effect=lambda _: net.equal(*args)),
            self.assertRaisesRegex(RuntimeError, "Reentrant"),
        ):
            net.equal(*args)
        with (
            patch.object(
                net,
                "_probe",
                side_effect=[torch.ones(8, dtype=torch.float64), RuntimeError("stop")],
            ),
            self.assertRaisesRegex(RuntimeError, "stop"),
        ):
            net.equal(*self.args, "tailPlain", None, self.mask)
        for field in (
            "_equal_rows",
            "_held",
            "_h42",
            "_marks",
            "_encoded",
            "_edit",
            "_audit",
            "_unedited",
            "_agreement",
            "_routing",
        ):
            self.assertIsNone(getattr(net, field))
        self.assertFalse(net._applied)
        torch.testing.assert_close(
            net.holdback(*self.args, "tailPlain"), baseline, rtol=0, atol=0
        )
        torch.testing.assert_close(net.equal(*args), initial, rtol=0, atol=0)

    def test_invalid_mask_and_policy(self):
        _, net, paths = setup(torch.float32)
        for bad in (
            None,
            self.mask.tolist(),
            self.mask.long(),
            self.mask[:, None],
            self.mask.repeat(2),
            self.mask.to_sparse(),
            self.mask.to("meta"),
        ):
            with self.assertRaises(ValueError):
                net.equal(*self.args, "plain", None, bad)
        for policy, w in (
            ("gated", paths["immediate"]),
            ("latePlain", None),
            ("plain", paths["immediate"]),
            ("immediate", None),
            ("late", None),
            ("readout", None),
            ("tailBound", paths["late"]),
            ("tailPlain", paths["tailBound"]),
        ):
            with self.assertRaises(ValueError):
                net.equal(*self.args, policy, w, self.mask)
        net.c["layer_types"].pop()
        with self.assertRaises(ValueError):
            net.equal(*self.args, "plain", None, self.mask)

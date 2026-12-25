"""Synthetic integration checks for signed decisions on paired Flow reads."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_flow_model as flow
    from rtm_repair_memodaydory_commit_gate import MODES, GatedFlow
    from test_repair_memodaydory_flow_model import toy


@unittest.skipIf(torch is None, "requires torch")
class TestGatedFlow(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))

    def clean(self, net):
        self.assertFalse(net._active or net._gate_seen or net._watch)
        for key in (
            "_gate_actions",
            "_flow_request",
            "_recall_trace",
            "_recall_request",
            "_marks",
        ):
            self.assertIsNone(getattr(net, key), key)

    def test_trust_erase_invert_and_restore(self):
        ref, ids, loc, heads = toy(torch.float32, end=48)
        net = GatedFlow(ref.c, ref.w)
        heads[0][-1] = -1.5
        heads[1][:-1] = 0.04 * heads[2]
        original = [v.clone() for v in heads]
        one = torch.ones(4, dtype=torch.int8)
        before = ref.flow(ids, loc, heads, "learned")
        for code in (1, 0, -1, 1):
            actions = one * code
            result = net.gated(ids, loc, heads, "learned", actions)
            if code == 0:
                expected = ref.flow(ids, loc, heads, "erase")
                self.assertFalse(result["delta"].any())
            elif code == -1:
                expected = ref.flow(ids, loc, [-heads[0], *heads[1:]], "learned")
                self.assertTrue((result["gate"] == 1).all())
            else:
                expected = before
            torch.testing.assert_close(result, expected, atol=0, rtol=0)
            torch.testing.assert_close(actions, one * code)
            self.clean(net)
        torch.testing.assert_close(heads, original, atol=0, rtol=0)
        torch.testing.assert_close(
            net.flow(ids, loc, heads, "learned"), before, atol=0, rtol=0
        )

    def test_mixed_weak_pairs_and_all_modes(self):
        ref, ids, loc, heads = toy(torch.float64)
        net = GatedFlow(ref.c, ref.w)
        heads[1][:-1] = 0.04 * heads[2]
        actions = torch.tensor([-1, 1, 0, -1], dtype=torch.int16)
        reference = {
            code: ref.flow(ids, loc, [code * heads[0], *heads[1:]], "learned")
            for code in (-1, 0, 1)
        }
        learned = net.gated(ids, loc, heads, "learned", actions)
        self.assertTrue(learned["pending"].all())
        self.assertFalse(learned["gate"].any())
        self.assertEqual(learned["soft"].tolist(), [0.0625, -0.0625, 0, 0.0625])
        for j, action in enumerate(actions.tolist()):
            for key, value in learned.items():
                span = j if len(value) == 4 else slice(2 * j, 2 * j + 2)
                torch.testing.assert_close(
                    value[span], reference[action][key][span], rtol=0, atol=0
                )
        for mode in MODES:
            log = net.gated(ids, loc, heads, mode, actions)
            self.clean(net)
            if mode == "erase":
                self.assertFalse(
                    any(
                        log[k].any()
                        for k in ("raw", "gate", "soft", "amplitude", "delta")
                    )
                )
                continue
            for key in ("h", "pre", "raw", "gate", "soft", "amplitude"):
                self.assertTrue(torch.equal(log[key], learned[key]))
            if mode in ("average", "proxy", "scalar"):
                self.assertFalse(log["delta"].any())
                self.assertTrue(torch.equal(log["post"], log["h"]))
                torch.testing.assert_close(
                    log["score"], learned["score"], rtol=1e-12, atol=1e-12
                )
                if mode == "proxy":
                    unit = torch.nn.functional.normalize(log["h"], dim=1)
                    expected = learned["amplitude"] * (unit @ heads[3])
                else:
                    expected = learned["amplitude"] * (
                        heads[4] if mode == "average" else 0
                    )
                torch.testing.assert_close(log["change"], expected)
            else:
                sign = -1 if mode == "reverse" else 1
                torch.testing.assert_close(log["delta"], sign * learned["delta"])

    def test_transfer_matches_direct_after_action(self):
        ref, ids, loc, heads = toy(torch.float64)
        net = GatedFlow(ref.c, ref.w)
        heads[0][-1] = 0.5
        h = ref.recall(ids, loc, None, "base")[1]
        unit = torch.nn.functional.normalize(h, dim=1)
        direction = unit[0] - unit[1]
        heads[1][:-1] = 0.48 * direction / direction.square().sum()
        heads[1][-1] = 0.25
        heads[2] = torch.nn.functional.normalize(unit[0] + unit[1], dim=0)
        for action in (1, -1, 0):
            actions = torch.tensor([action, 0, -1, 1], dtype=torch.int32)
            log = net.gated(ids, loc, heads, "learned", actions)
            self.assertEqual(log["strong"][:2].tolist(), [True, False])
            self.assertEqual(bool(log["sent"][1]), action != 0)
            self.assertEqual(bool(log["pending"][1]), action == 0)
            if action:
                self.assertEqual(bool(log["bits"][1]), action < 0)
            for mode in ("scalar", "average", "proxy"):
                direct = net.gated(ids, loc, heads, mode, actions)
                for key in (
                    "strong",
                    "sent",
                    "pending",
                    "amplitude",
                    "raw",
                    "gate",
                    "soft",
                ):
                    self.assertTrue(torch.equal(log[key], direct[key]), key)
                early = ~log["pending"]
                self.assertTrue(torch.equal(log["bits"][early], direct["bits"][early]))

    def test_bad_input_and_cleanup_after_callback_failure(self):
        ref, ids, loc, heads = toy(torch.float32)
        net = GatedFlow(ref.c, ref.w)
        actions = torch.ones(4, dtype=torch.long)
        for bad in (
            None,
            [1] * 4,
            actions.bool(),
            actions.float(),
            actions.byte(),
            actions[:, None],
            actions[:3],
            actions * -2,
            actions * 2,
            actions.to_sparse(),
            torch.ones(4, dtype=torch.long, device="meta"),
        ):
            with self.assertRaises(ValueError):
                net.gated(ids, loc, heads, "learned", bad)
        with self.assertRaises(ValueError):
            net.gated(ids, loc, heads, "hard", actions)
        with (
            patch.object(flow, "route", side_effect=RuntimeError("stop")),
            self.assertRaisesRegex(RuntimeError, "stop"),
        ):
            net.gated(ids, loc, heads, "scalar", -actions)
        self.clean(net)
        with (
            patch.object(core, "margin", side_effect=RuntimeError("tail")),
            self.assertRaisesRegex(RuntimeError, "tail"),
        ):
            net.gated(ids, loc, heads, "full", actions)
        self.clean(net)
        for mode in ("learned", "hard"):
            expected = ref.flow(ids, loc, heads, mode)
            torch.testing.assert_close(
                net.flow(ids, loc, heads, mode), expected, rtol=0, atol=0
            )
        self.clean(net)

"""Synthetic checks for independent exits and within-pair transfer."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_recall_model as recall
    import rtm_repair_memodaydory_relay_model as relay
    from test_repair_memodaydory_isolate_model import batch
    from test_repair_memodaydory_suffix_model import readers


def toy(dtype, end=6):
    old, _, w = readers(dtype, end)
    theta = torch.zeros(9, dtype=dtype)
    return old, relay.Relay(old.c, old.w), w, theta


def mixed_theta(h):
    # Specify scores directly on the seven distinct synthetic endpoints.
    # Rows 2 and 3 have identical tokens and are both deliberately weak.
    rows = [0, 1, 2, 4, 5, 6, 7]
    x = h[rows] / h[rows].norm(dim=1, keepdim=True)
    design = torch.cat((x, x.new_ones(7, 1)), dim=1)
    targets = x.new_tensor([0.7, 0.0, 0.0, 0.0, -0.7, 0.6, -0.6])
    return torch.linalg.lstsq(design, targets, driver="gelsd").solution


@unittest.skipIf(torch is None, "requires torch")
class RelayRead(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        self.ids, self.loc = batch()

    def cleared(self, net):
        self.assertFalse(net._active)
        for name in (
            "_encoded",
            "_marks",
            "_ids",
            "_snapshot",
            "gather",
            "_recall_request",
            "_recall_trace",
        ):
            self.assertIsNone(getattr(net, name), name)

    def test_all_weak_matches_full_unadjusted_read(self):
        for dtype in (torch.float32, torch.float64):
            for end in (6, 48):
                old, net, w, theta = toy(dtype, end)
                base = old.recall(self.ids, self.loc, None, "base")[-1]
                for mode, weight, transfer in (
                    ("base", None, False),
                    ("learned", w, True),
                    ("direct", w, True),
                    ("learned", w * 0, False),
                ):
                    args = self.ids, self.loc, weight, mode
                    expected = old.recall(*args)
                    with (
                        self.subTest(dtype=dtype, end=end, mode=mode),
                        patch.object(recall, "_adjust", side_effect=AssertionError),
                        patch.object(
                            recall, "features", wraps=recall.features
                        ) as features,
                    ):
                        bits, now, sent, orient, raw, margins = net.relay(
                            *args, theta, transfer
                        )
                        self.assertEqual(features.call_count, int(mode != "base"))
                        self.assertFalse(now.any() or sent.any() or orient.any())
                        self.assertTrue(torch.equal(bits, expected[-1] > 0))
                        self.assertTrue(torch.equal(raw, expected[3]))
                        self.assertTrue(torch.equal(margins, expected[-1]))
                        if mode != "learned" or not weight.any():
                            self.assertTrue(torch.equal(margins, base))
                        self.cleared(net)

    def test_strict_thresholds_conflicts_and_zero_norm(self):
        h = torch.eye(8) * torch.arange(1, 9)[:, None]
        theta = torch.tensor([0.25, -0.24, 0.2, -0.25, 0.8, -0.6, 0.1, 0.0, 0.0])
        relation = torch.tensor([0.25, -0.25, -1.0, 1.0])
        bits, now, sent, orient, raw = relay._early(h, theta, relation, True)
        self.assertTrue(torch.equal(orient, theta[:-1]))
        self.assertTrue(torch.equal(raw, relation))
        self.assertEqual(now.nonzero().flatten().tolist(), [0, 3, 4, 5])
        self.assertEqual(sent.nonzero().flatten().tolist(), [1, 2])
        self.assertEqual(
            bits[now | sent].tolist(), [True, False, False, False, True, False]
        )
        weaker = torch.nextafter(relation, torch.zeros_like(relation))
        self.assertFalse(relay._early(h, theta, weaker, True)[2].any())
        self.assertFalse(relay._early(h, theta, relation, False)[2].any())
        theta[-1] = -0.25
        bits, now, sent, orient, _ = relay._early(h * 0, theta, relation, True)
        self.assertTrue(now.all())
        self.assertFalse(bits.any() or sent.any())
        self.assertTrue((orient == -0.25).all())

    def test_mixed_exits_use_identical_pre_edit_evidence(self):
        for end in (6, 48):
            old, net, w, _ = toy(torch.float64, end)
            w.zero_()
            w[-1] = 1.25
            h = old.recall(self.ids, self.loc, None, "base")[1]
            theta = mixed_theta(h)
            for transfer in (False, True):
                reference = None
                for mode in ("direct", "learned"):
                    args = self.ids, self.loc, w, mode
                    full = old.recall(*args)
                    with (
                        self.subTest(end=end, transfer=transfer, mode=mode),
                        patch.object(net, "layer", wraps=net.layer) as layer,
                        patch.object(
                            recall, "features", wraps=recall.features
                        ) as features,
                    ):
                        result = net.relay(*args, theta, transfer)
                        bits, now, sent, orient, raw, margins = result
                        self.assertEqual(features.call_count, 1)
                        self.assertEqual(now.nonzero().flatten().tolist(), [0, 5, 6, 7])
                        self.assertEqual(
                            sent.nonzero().flatten().tolist(),
                            [1, 4] if transfer else [],
                        )
                        self.assertTrue((raw == 1.25).all())
                        self.assertTrue(torch.equal(bits[now], orient[now] > 0))
                        if transfer:
                            self.assertEqual(bits[sent].tolist(), [False, True])
                        keep = ~(now | sent)
                        self.assertTrue(torch.equal(bits[keep], margins > 0))
                        torch.testing.assert_close(
                            margins, full[-1][keep], rtol=1e-12, atol=1e-12
                        )
                        sizes = [len(c.args[0]) for c in layer.call_args_list]
                        self.assertEqual(sizes, [8] * 43 + [int(keep.sum())] * 9)
                        if reference is None:
                            reference = result[1:5]
                        else:
                            torch.testing.assert_close(
                                result[1:5], reference, rtol=0, atol=0
                            )
                        self.cleared(net)

    def test_all_immediate_and_zero_final_margin(self):
        _, net, w, theta = toy(torch.float32, 48)
        args = self.ids, self.loc, w, "learned"
        theta[-1] = 0.25
        with (
            patch.object(core, "margin", side_effect=AssertionError),
            patch.object(net, "layer", wraps=net.layer) as layer,
        ):
            bits, now, sent, _, _, margins = net.relay(*args, theta, True)
            self.assertTrue(bits.all() and now.all())
            self.assertFalse(sent.any())
            self.assertEqual(margins.shape, (0,))
            self.assertEqual(layer.call_count, 43)
        self.cleared(net)
        theta[-1] = 0.1
        with patch.object(core, "margin", return_value=torch.zeros(8)):
            bits, now, sent, *_ = net.relay(*args, theta, True)
        self.assertFalse(bits.any() or now.any() or sent.any())
        self.cleared(net)

    def test_wrong_relation_recovery_and_pair_isolation(self):
        old, net, w, _ = toy(torch.float64)
        theta = mixed_theta(old.recall(self.ids, self.loc, None, "base")[1])
        w.zero_()
        w[-1] = 0.75
        args = self.ids, self.loc, w, "learned", theta, True
        original = net.relay(*args)
        wrong = net.relay(self.ids, self.loc, -w, "learned", theta, True)
        self.assertTrue(torch.equal(original[0] ^ wrong[0], original[2]))
        changed = self.ids.clone()
        changed[0, 1] = 9
        other = net.relay(changed, *args[1:])
        for i in range(4):
            self.assertTrue(torch.equal(original[i][2:], other[i][2:]))
        self.assertTrue(torch.equal(original[4][1:], other[4][1:]))
        torch.testing.assert_close(net.relay(*args), original, atol=0, rtol=0)
        self.cleared(net)

    def test_validation_failure_cleanup_and_retry(self):
        old, net, w, theta = toy(torch.float32)
        args = self.ids, self.loc, w, "learned"
        for invalid in (
            None,
            theta.double(),
            theta[:-1],
            theta[None],
            theta.to("meta"),
            theta.to_sparse(),
            theta * torch.nan,
        ):
            with self.assertRaises(ValueError):
                net.relay(*args, invalid, True)
        for flag in (0, 1, None, torch.tensor(True)):
            with self.assertRaises(ValueError):
                net.relay(*args, theta, flag)
        with self.assertRaises(ValueError):
            net.relay(self.ids, self.loc, None, "base", theta, True)
        with self.assertRaises(ValueError):
            net.relay(self.ids, self.loc, w, "reverse", theta, True)
        with (
            patch.object(
                relay, "_early", side_effect=lambda *_: net.relay(*args, theta, True)
            ),
            self.assertRaisesRegex(RuntimeError, "Reentrant"),
        ):
            net.relay(*args, theta, True)
        self.cleared(net)
        expected = old.recall(*args)
        huge = torch.full_like(theta, torch.finfo(theta.dtype).max)
        huge[:-1] *= expected[1][0].sign()
        with self.assertRaisesRegex(ArithmeticError, "orientation"):
            net.relay(*args, huge, True)
        self.cleared(net)
        self.assertTrue(torch.equal(net.relay(*args, theta, True)[-1], expected[-1]))
        self.cleared(net)

"""Small independent block-43 probes on unregistered toy seeds."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_model import Dory, recurrent
    from rtm_repair_memodaydory_row_model import PackedLast
    from rtm_repair_memodaydory_step43_dense import anchored, dense


@unittest.skipIf(torch is None, "requires torch")
class DenseRead(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))

    def test_full_logits_and_block43(self):
        for dtype, tol in ((torch.float32, 2e-5), (torch.float64, 1e-12)):
            cfg, w, ids, loc, heads = fixture(dtype, 37160)
            heads[0].zero_()
            heads[0][-1] = -0.125
            heads[1].zero_()
            heads[1][-1] = 0.5
            report = dense(cfg, w, ids, loc, heads)
            self.assertEqual(len(report), 10)
            self.assertFalse(any(t.requires_grad for t in report.values()))
            h = report["h42"]
            cap = h.norm(dim=1).reshape(4, 2).amin(1).repeat_interleave(2)
            a = 0.05 * cap / 16
            torch.testing.assert_close(report["amplitude"], a)
            self.assertTrue((report["raw"] == -0.125).all())
            net = Dory(cfg, w, backend=recurrent)
            logits = net.logits(ids, 1)[torch.arange(8), loc[:, 0]]
            self.assertTrue(
                torch.equal(report["plainFinal"], logits[:, 1] - logits[:, 2])
            )
            for tag, sign in (("plain", 0), ("write", 1), ("reverse", -1)):
                shifted = h + sign * a[:, None] * heads[2]
                block = net.layer(shifted[:, None], 43, net.conditions(1)[0])
                torch.testing.assert_close(
                    report[tag + "43"], block[:, 0], rtol=tol, atol=tol
                )
            self.assertFalse(torch.equal(report["writeFinal"], report["reverseFinal"]))

    def test_positive_relation_and_removal(self):
        args = fixture(torch.float64, 37161)
        relation, theta, *_ = args[-1]
        relation.zero_()
        relation[-1] = 2.0
        result = dense(*args)
        h = result["h42"]
        o = torch.nn.functional.normalize(h) @ theta[:-1]
        size = 0.05 * h.norm(dim=1).reshape(4, 2).amin(1)
        expected = size * (o[::2] - o[1::2]).sign()
        self.assertTrue(expected.any())
        torch.testing.assert_close(result["amplitude"][::2], expected)
        torch.testing.assert_close(result["amplitude"][1::2], -expected)
        relation.zero_()
        erased = dense(*args)
        self.assertFalse(erased["delta"].any())
        for key in ("43", "Final"):
            for tag in ("write", "reverse"):
                self.assertTrue(torch.equal(erased["plain" + key], erased[tag + key]))

    def test_packed_anchor_and_independent_continuation(self):
        for dtype, tol in ((torch.float32, 2e-5), (torch.float64, 1e-12)):
            args = fixture(dtype, 37162)
            cfg, w, ids, loc, heads = args
            state = PackedLast(cfg, w)
            _, h, _, raw, _, tail = state.recall(ids, loc, heads[0], "direct")
            frozen = anchored(*args)
            self.assertTrue(torch.equal(frozen["h42"], h))
            self.assertTrue(torch.equal(frozen["raw"], raw))
            torch.testing.assert_close(frozen["plainFinal"], tail, rtol=tol, atol=tol)
            reference = Dory(cfg, w, backend=recurrent)
            for tag, sign in (("plain", 0), ("write", 1), ("reverse", -1)):
                x = h + sign * frozen["delta"]
                block = reference.layer(x[:, None], 43, reference.conditions(1)[0])
                torch.testing.assert_close(
                    frozen[tag + "43"], block[:, 0], rtol=tol, atol=tol
                )
            self.assertFalse(torch.equal(frozen["writeFinal"], frozen["reverseFinal"]))

    def test_anchored_rejects_later_seam(self):
        cfg, w, ids, loc, heads = fixture(torch.float64, 37163)
        cfg.update(n_recurrent_layers=29, n_output_layers=9)
        with self.assertRaisesRegex(ValueError, "seam"):
            anchored(cfg, w, ids, loc, heads)

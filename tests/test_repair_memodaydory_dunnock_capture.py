"""DUNNOCK device capture checks with handwritten, width-four Dory rows."""

import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_dunnock_capture as c
import torch
from test_repair_memodaydory_dunnock_kernel import explicit, hand


def panel_input():
    net, rows, mask = hand(dtype=torch.float32)
    ids = rows.repeat(9, 1)[:-1]
    masks = mask.repeat(9, 1, 1)[:-1]
    ids[-1, -1] = 0
    masks[-1, 2, -1] = False
    lengths = (ids > 0).sum(-1)
    info = np.zeros((17, 2, 15), dtype=np.int64)
    info[:, 1, 0] = 1
    info[9:12, :, 0] = [1, 0]
    edited = np.ones((9, 2), dtype=np.bool_)
    original = torch.from_numpy(info[8:, :, 0])
    roles = torch.stack((original, 1 - original, original, 1 - original))
    return net, ids, masks, lengths, info, edited, (roles, True)


class Capture(unittest.TestCase):
    def test_same_finish_with_different_context_and_position(self):
        net, ids, mask = hand(dtype=torch.float32)
        ids[1, 7:9] = ids[0, 8:]
        mask[1, 0, 7] = False
        mask[1, 2, 7:9] = True
        mask[1, 2, 9] = False
        solo, lengths, index = c.isolated(net, ids, mask)
        self.assertEqual(index.tolist(), [0, 0])
        self.assertEqual(lengths.tolist(), [3, 3])
        self.assertTrue(torch.equal(solo[0], solo[1]))
        expected = net.w["model.embed_tokens.weight"][torch.tensor([[1, 3, 2]])]
        for layer in range(5):
            expected = net.layer(expected, layer)
        torch.testing.assert_close(solo[0], expected[0, 1:].mean(0))
        ids[1, 7:9] = ids[1, 7:9].flip(0)
        other, _, index = c.isolated(net, ids, mask)
        self.assertEqual(index.tolist(), [0, 1])
        self.assertFalse(torch.equal(other[0], other[1]))

    def test_physical_arms_and_mode_selected_replay(self):
        args = panel_input()
        net, ids, masks, lengths, _, edited, (roles, _) = args
        log = io.StringIO()
        original = c.k.actual
        with redirect_stdout(log), patch.object(c.k, "actual", wraps=original) as call:
            cache, flags = c.panel(*args)
        self.assertEqual(call.call_count, 7)
        self.assertEqual(
            log.getvalue().splitlines(), [f"completed prefix {i}" for i in range(3)]
        )
        self.assertEqual(set(flags), c.FLAGS)
        self.assertTrue(all(flags.values()), flags)
        self.assertEqual(cache["fields"].shape, (4, 17, 3, 4))
        self.assertEqual(cache["plain1"].shape, (17, 3, 4))
        self.assertEqual(cache["unwritten"].shape, (17, 3, 4))
        np.testing.assert_allclose(
            cache["unwritten"], cache["fields"][1], atol=1e-5, rtol=1e-4
        )
        self.assertEqual(cache["isolated"].shape, (17, 4))
        self.assertEqual(cache["foldError"].shape, (17, 2, 3, 2))
        self.assertEqual(cache["foldError"].dtype, np.float64)
        self.assertEqual(cache["cost"][-1].tolist(), [9, 9] * 3)
        np.testing.assert_array_equal(cache["lengths"], lengths.numpy())
        np.testing.assert_array_equal(cache["fieldMask"], masks.numpy())
        np.testing.assert_array_equal(cache["edited"], edited)
        self.assertTrue(cache["nonzero"].all())
        self.assertIs(cache["written"], cache["native"])
        self.assertIs(cache["mlp"], cache["frozen"])
        for key in ("native", "folded", "late", "frozen", "residual"):
            self.assertEqual(cache[key].shape, (17, 2, 3, 4))
        for step, suffix in enumerate(("New", "Undo", "Again"), 1):
            picked = cache["native"][8:][np.arange(9)[:, None], roles[step].numpy()]
            np.testing.assert_array_equal(cache["edit" + suffix], picked)
        x = net.w["model.embed_tokens.weight"][ids[:2]]
        means = c.means(masks[:2])
        for r in (0, 1):
            ref = torch.bmm(means, explicit(net, x, r))
            np.testing.assert_allclose(
                cache["native"][:2, r], ref.numpy(), rtol=1e-4, atol=1e-5
            )
        baseline = net.layer(x, 0)
        h1 = net.layer(baseline, 1)
        h2 = net.layer(h1, 2)
        h4 = net.layer(net.layer(h2, 3), 4)
        for level, h in enumerate((x, baseline, h2, h4)):
            np.testing.assert_allclose(
                cache["fields"][level, :2], torch.bmm(means, h).numpy(), atol=1e-5
            )
        np.testing.assert_allclose(
            cache["plain1"][:2], torch.bmm(means, h1).numpy(), atol=1e-5
        )
        for r in (0, 1):
            revised = c.s.write(baseline, c.boundaries(masks[:2]), torch.full((2,), r))
            check = torch.bmm(means, net.layer(net.layer(revised, 1), 2))
            np.testing.assert_allclose(
                cache["residual"][:2, r], check.numpy(), atol=1e-5
            )

    def test_bad_padding_edit_and_missing_finish_rejected(self):
        args = panel_input()
        _, ids, masks, lengths, info, edited, (roles, _) = args
        masks[-1, 2, -1] = True
        with self.assertRaises(ValueError):
            c.validate(ids, masks, lengths, info, edited, roles)
        masks[-1, 2, -1] = False
        roles[2, 1, 0] ^= 1
        with self.assertRaises(ValueError):
            c.validate(ids, masks, lengths, info, edited, roles)
        masks[0, 2] = False
        with self.assertRaises(ValueError):
            c.isolated(args[0], ids, masks)

    def test_replay_detects_tampering_in_cached_outputs(self):
        net, ids, masks, *_ = panel_input()
        x = net.w["model.embed_tokens.weight"][ids[:2]]
        tape = c.k.prepare(net, x, masks[:2], c.means(masks[:2]))
        paths, real, _ = c.k.capture_paths(net, tape)
        base = torch.tensor([[0, 1], [1, 0]])
        roles = torch.stack((base, 1 - base, base, 1 - base))
        bad = paths["native"].clone()
        bad[0, 0, 2, 0] += 1
        _, flags = c.replay(net, tape, real, bad, roles, True)
        self.assertFalse(flags["liveBaseline"])
        self.assertTrue(flags["liveRestored"])


if __name__ == "__main__":
    unittest.main()

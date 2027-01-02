import io
import re
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_wigeon_capture as s
import torch


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("extra BOS")
        offsets = [m.span() for m in re.finditer(r" ?\S+", text)]
        return SimpleNamespace(ids=list(range(2, 2 + len(offsets))), offsets=offsets)


class FakeNet:
    def __init__(self):
        self.w = {
            "model.embed_tokens.weight": torch.arange(256, dtype=torch.float32).reshape(
                64, 4
            )
        }
        self.calls = []

    def layer(self, x, i):
        self.calls.append((i, len(x), x.size(1)))
        if i == 1:
            return x + 2
        return x.cumsum(1) + (i + 1)


def inputs():
    text = ["a | B first | A x y | end", "나 | A 새 | B 하 나 | 두 개"] * 4
    text.append("few | B y | A x | e")
    ids, masks, cost = s.d.tokens(Tokenizer(), text)
    info = np.zeros((9, 2, 15), dtype=np.int64)
    info[:, 1, 0] = 1
    info[6, :, 0] = [1, 0]
    edited = np.array([[True, False], [False, False], [False, False], [True, False]])
    prior = info[-len(edited) :].copy()
    new = prior.copy()
    new[:, :, 0][edited] ^= 1
    return ids, masks, cost[:, 0], info, edited, [prior, new, prior.copy(), new.copy()]


class WigeonCaptureTest(unittest.TestCase):
    def test_original_audit_survives_actual_revision(self):
        history = {
            "events": [[[0], [1]], [[1], [0]]],
            "refs": [[[7], [8]], [[8], [7]]],
            "audit": [[[[0, 1]], [[0, 0]]], [[[1, 1]], [[1, 0]]]],
        }

        def hand_table(h):
            return h["events"][0][0][0], h["refs"][0][0][0], h["audit"][0][0][0]

        with patch(
            "rtm_repair_memodaydory_gudgeon_policy.memory", side_effect=hand_table
        ):
            tables = s.table_sequence(history)
        self.assertEqual(tables, [(0, 7, [0, 1]), (1, 8, [0, 1])] * 2)
        self.assertEqual(history["events"][0][0], [0])

    def test_both_signs_and_common_tokens(self):
        ids, masks, *_ = inputs()
        h = ids[:2, :, None].float()
        original = h.clone()
        f = torch.bmm(s.means(masks[:2]), h)
        end = masks[:2, 2]
        source = torch.tensor([0, 1])
        # Row 0 has A=(8+9)/2, B=5, row 1 has A=5, B=(8+9)/2.
        left = s.write(h, end, f, source)
        right = s.write(h, end, f, 1 - source)
        self.assertTrue(torch.equal(h, original))
        for new in (left, right):
            self.assertTrue(s.d.same(new[~end], original[~end]))
        self.assertEqual(left[end].flatten().tolist(), [12.75, 12.75, 13.75])
        self.assertEqual(right[end].flatten().tolist(), [9.25, 9.25, 10.25])
        self.assertTrue(torch.equal(left + right, 2 * original))
        with self.assertRaises(ValueError):
            s.write(h, end, f, torch.tensor([1, 2]))

    def test_shared_offset_cancels_and_zero_contrast_is_noop(self):
        ids, masks, *_ = inputs()
        h = ids[:2, :, None].float()
        f = torch.bmm(s.means(masks[:2]), h)
        end = masks[:2, 2]
        source = torch.tensor([1, 1])
        a = s.write(h, end, f, source)
        f[:, :2] += 10
        self.assertTrue(s.d.same(a, s.write(h, end, f, source)))
        f[:, 0] = f[:, 1]
        self.assertTrue(s.d.same(h, s.write(h, end, f, source)))

    def test_panel_replay_and_padded_accounting(self):
        args = inputs()
        ids, masks, lengths, info, edited, _ = args
        net = FakeNet()
        log = io.StringIO()
        with redirect_stdout(log):
            cache, proof = s.panel(net, *args)
        self.assertEqual(
            log.getvalue().splitlines(), ["completed prefix 0", "completed prefix 1"]
        )
        self.assertEqual(set(proof), s.FLAGS)
        self.assertEqual(len(proof), 11)
        self.assertTrue(all(type(v) is bool and v for v in proof.values()))
        self.assertEqual(cache["fields"].shape, (4, 9, 3, 4))
        for name in ("native", "mlp", "written"):
            self.assertEqual(cache[name].dtype, np.float32)
            self.assertEqual(cache[name].shape, (9, 2, 4))
        self.assertEqual(cache["cost"][0].tolist(), [11, 12] * 3)
        self.assertEqual(cache["cost"][1].tolist(), [12, 12] * 3)
        self.assertEqual(cache["cost"][-1].tolist(), [10, 10] * 3)
        # One baseline plus both forced roles and four revision replays.
        self.assertEqual(sum(i == 0 for i, _, _ in net.calls), 14)
        self.assertEqual(sum(i == 2 for i, _, _ in net.calls), 2)
        self.assertEqual({(n, w) for _, n, w in net.calls}, {(8, 12), (1, 10)})
        native = cache["native"][-4:]
        before = native[np.arange(4)[:, None], info[-4:, :, 0]]
        np.testing.assert_array_equal(cache["editNew"][~edited], before[~edited])
        np.testing.assert_array_equal(cache["editNew"][edited], native[[0, 3], 1])
        np.testing.assert_array_equal(cache["editUndo"], before)
        np.testing.assert_array_equal(cache["editAgain"], cache["editNew"])
        # Recompute each unpadded answer without relying on field packing.
        check = FakeNet()
        for i in range(len(ids)):
            n = int(lengths[i])
            emb = check.w["model.embed_tokens.weight"][ids[i, :n]]
            a, b, end = masks[i, :, :n]
            shift = (emb[a].mean(0) - emb[b].mean(0)) / 2
            for role in (0, 1):
                z = emb.clone()
                z[end] += shift * (1 - 2 * role)
                for j, key in enumerate(("written", "native", "mlp")):
                    if j:
                        z = check.layer(z[None], j - 1)[0]
                    np.testing.assert_array_equal(
                        cache[key][i, role], z[end].mean(0).numpy()
                    )

    def test_identical_commands_do_not_count_as_a_write(self):
        args = inputs()
        ids, masks = args[:2]
        ids[-1, masks[-1, 1]] = ids[-1, masks[-1, 0]]
        with redirect_stdout(io.StringIO()):
            cache, proof = s.panel(FakeNet(), *args)
        self.assertTrue(all(proof.values()))
        self.assertEqual(cache["nonzero"].dtype, np.bool_)
        self.assertEqual(cache["nonzero"].tolist(), [True, True, True, False])
        for key in ("written", "native", "mlp"):
            np.testing.assert_array_equal(cache[key][-1, 0], cache[key][-1, 1])
        np.testing.assert_array_equal(cache["native"][-1, 0], cache["fields"][1, -1, 2])

    def test_mixed_batch_replays_match_homogeneous_branches(self):
        args = inputs()
        _, _, _, info, edited, tables = args
        edited[1, 0] = True
        for v in tables[1::2]:
            v[1, 0, 0] ^= 1
        with redirect_stdout(io.StringIO()):
            cache, proof = s.panel(FakeNet(), *args)
        self.assertTrue(all(proof.values()))
        self.assertEqual(info[-4:, 0, 0].tolist(), [0, 1, 0, 0])
        np.testing.assert_array_equal(
            cache["editNew"][edited], cache["native"][[5, 6, 8], [1, 0, 1]]
        )

    def test_edit_scope_and_padding_guard(self):
        ids, masks, lengths, info, edited, tables = inputs()
        tables[1][0, 1, 3] = 1
        with self.assertRaises(ValueError):
            s.edit_roles(info[-4:], edited, tables)
        tables[1][0, 1, 3] = 0
        masks[-1, 0, -1] = True
        with self.assertRaises(ValueError):
            s.panel(FakeNet(), ids, masks, lengths, info, edited, tables)
        masks[-1, 0, -1] = False
        masks[0, 0, 0] = True
        with self.assertRaises(ValueError):
            s.panel(FakeNet(), ids, masks, lengths, info, edited, tables)


if __name__ == "__main__":
    unittest.main()

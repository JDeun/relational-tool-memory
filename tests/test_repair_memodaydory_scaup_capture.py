import io
import re
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_scaup_capture as s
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


class ScaupCaptureTest(unittest.TestCase):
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

    def test_gather_keeps_order_and_ignores_padding(self):
        ids, mask, _, *_ = inputs()
        x = ids[:2, :, None].float()
        a = s.pack(x, mask[:2], 0)
        b = s.pack(x, mask[:2], 1)
        self.assertEqual(a.lengths.tolist(), [3, 3])
        self.assertEqual(b.lengths.tolist(), [2, 4])
        self.assertEqual(a.states[:, :, 0].tolist(), [[8, 9, 11], [5, 11, 12]])
        self.assertEqual(b.states[:, :, 0].tolist(), [[5, 11, 0, 0], [8, 9, 11, 12]])
        self.assertEqual(a.weights[0].tolist(), [[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]])
        self.assertEqual(b.weights[0].tolist(), [[1, 0, 0, 0], [0, 1, 0, 0]])
        net = FakeNet()
        m, y = s.pass_layers(net, b)
        self.assertEqual(m[0, :, 0].tolist(), [7, 13])
        self.assertEqual(y[0, :, 0].tolist(), [10, 23])
        b.states[0, 2:] = 1000
        self.assertTrue(s.d.matched((m, y), s.pass_layers(net, b)))

    def test_panel_replay_and_padded_accounting(self):
        args = inputs()
        ids, masks, _, info, edited, _ = args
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
        for name in ("native", "mlp", "pooled"):
            self.assertEqual(cache[name].dtype, np.float32)
            self.assertEqual(cache[name].shape, (9, 2, 2, 4))
        self.assertEqual(cache["cost"][0].tolist(), [11, 12, 3, 3, 2, 4])
        self.assertEqual(cache["cost"][1].tolist(), [12, 12, 3, 3, 4, 4])
        self.assertEqual(cache["cost"][-1].tolist(), [10, 10, 2, 2, 2, 2])
        # 1 complete prefix, 2 token suffixes, 2 pooled suffixes, and
        # 4 actual revision suffixes, in each of two affected batches.
        self.assertEqual(sum(i == 2 for i, _, _ in net.calls), 18)
        native = cache["native"][-4:]
        before = native[np.arange(4)[:, None], info[-4:, :, 0]]
        np.testing.assert_array_equal(cache["editNew"][~edited], before[~edited])
        np.testing.assert_array_equal(cache["editNew"][edited], native[[0, 3], 1])
        np.testing.assert_array_equal(cache["editUndo"], before)
        np.testing.assert_array_equal(cache["editAgain"], cache["editNew"])
        # Compare every example with a slow, unpadded gather and pool by hand.
        check = FakeNet()
        for i in range(len(ids)):
            emb = check.w["model.embed_tokens.weight"][ids[i]]
            h0 = check.layer(emb[None], 0)[0]
            for role in (0, 1):
                chosen = h0[masks[i, role]]
                ending = h0[masks[i, 2]]
                joined = torch.cat((chosen, ending))
                first = check.layer(joined[None], 1)
                last = check.layer(first, 2)[0]
                means = torch.stack(
                    [last[: len(chosen)].mean(0), last[len(chosen) :].mean(0)]
                )
                np.testing.assert_allclose(
                    cache["native"][i, role], means.numpy(), rtol=1e-6
                )
                pooled = torch.stack([chosen.mean(0), ending.mean(0)])[None]
                expected = check.layer(check.layer(pooled, 1), 2)[0]
                np.testing.assert_allclose(
                    cache["pooled"][i, role], expected.numpy(), rtol=1e-6
                )
        self.assertFalse(np.array_equal(cache["native"], cache["pooled"]))

    def test_intervention_uses_only_chosen_source(self):
        ids, masks, *_ = inputs()
        layer0 = ids[:2, :, None].float()
        selected = torch.tensor([1, 0])
        rows = torch.tensor([0, 1])
        first = s.rerun(FakeNet(), layer0, masks[:2], rows, selected)
        changed = layer0.clone()
        for i in range(2):
            changed[i, masks[i, 1 - selected[i]]] += 100
        second = s.rerun(FakeNet(), changed, masks[:2], rows, selected)
        self.assertTrue(s.d.matched(first, second))

    def test_edit_scope_and_padding_guard(self):
        ids, masks, lengths, info, edited, tables = inputs()
        tables[1][0, 1, 3] = 1
        with self.assertRaises(ValueError):
            s.edit_roles(info[-4:], edited, tables)
        tables[1][0, 1, 3] = 0
        masks[-1, 0, -1] = True
        with self.assertRaises(ValueError):
            s.panel(FakeNet(), ids, masks, lengths, info, edited, tables)
        masks[0, 0, 0] = True
        with self.assertRaises(ValueError):
            s.pack(ids[:, :, None].float(), masks, 0)


if __name__ == "__main__":
    unittest.main()

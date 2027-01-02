import re
import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_memodaydory_dovekie_capture as d
import torch


class Tokenizer:
    def __init__(self):
        self.calls = []

    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("unexpected automatic BOS")
        self.calls.append(text)
        offsets = [m.span() for m in re.finditer(r" ?\S+|\s", text)]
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
        self.calls.append((i, x.shape[0], x.shape[1]))
        return x + 1 if i == 1 else x.cumsum(1) + (i + 1)


class DovekieCaptureTest(unittest.TestCase):
    def test_full_text_offsets_padding_and_canonical_order(self):
        prompts = [
            "가 | B 오른 쪽 | A 왼편 | 끝",
            "the place | A  red | B blue | keep this word",
        ]
        tok = Tokenizer()
        ids, masks, cost = d.tokens(tok, prompts)
        self.assertEqual(tok.calls, prompts)
        self.assertTrue((ids[:, 0] == 1).all())
        self.assertFalse(masks[:, :, 0].any())
        self.assertEqual(masks.sum(2).tolist(), [[1, 2, 1], [1, 1, 3]])
        self.assertEqual(ids[0, masks[0, 0]].tolist(), [9])
        self.assertEqual(ids[0, masks[0, 1]].tolist(), [5, 6])
        self.assertEqual(cost[:, 0].tolist(), [11, 14])
        self.assertEqual(cost[:, 1].tolist(), [14, 14])
        self.assertFalse(masks[0, :, 11:].any())
        model = FakeNet()
        out = d.summarize(model, ids, masks)
        self.assertEqual(tuple(out.shape), (4, 2, 3, 4))
        self.assertEqual(model.calls, [(i, 2, 14) for i in range(5)])
        fresh = FakeNet()
        states = fresh.w["model.embed_tokens.weight"][ids]
        for level in (-1, 0, 1, 2, 3, 4):
            if level >= 0:
                states = fresh.layer(states, level)
            if level in (-1, 0, 2, 4):
                ix = (-1, 0, 2, 4).index(level)
                for j in range(2):
                    for k in range(3):
                        torch.testing.assert_close(
                            out[ix, j, k], states[j, masks[j, k]].mean(0)
                        )

    def test_invalid_fields(self):
        for text in (
            "ctx | A first | A other | last",
            "x | B | A head | end",
            "ctx| A x | B y | z",
            "ctx | C a | B b | last",
        ):
            with self.assertRaises(ValueError):
                d.spans(text)

    @staticmethod
    def inputs():
        fields = torch.arange(4 * 5 * 3 * 4, dtype=torch.float32).reshape(4, 5, 3, 4)
        info = np.zeros((5, 2, 15), dtype=np.int64)
        info[:, :, 0] = [[0, 1], [1, 0], [1, 0], [0, 1], [1, 0]]
        mask = np.array([[True, False], [False, False], [True, False]])
        old = info[2:].copy()
        new = old.copy()
        new[:, :, 0][mask] ^= 1
        return fields, info, mask, [old, new, old.copy(), new.copy()]

    def test_routing_actual_replay_and_cost(self):
        model = FakeNet()
        fields, info, mask, revisions = self.inputs()
        cache, proof = d.panel(model, fields, info, mask, revisions)
        self.assertEqual(len(proof), 11)
        self.assertTrue(all(type(v) is bool and v for v in proof.values()))
        for k in (*d.LEVELS, "internal", "mlp", "late", "plain", "removed", "opposite"):
            self.assertEqual(cache[k].shape, (5, 2, 2, 4), k)
        for k in ("editNew", "editUndo", "editAgain"):
            self.assertEqual(cache[k].shape, (3, 2, 2, 4), k)
        self.assertEqual(model.calls.count((1, 5, 2)), 5)
        self.assertEqual(model.calls.count((2, 5, 2)), 5)
        self.assertEqual(model.calls.count((1, 5, 3)), 1)
        self.assertEqual(model.calls.count((2, 2, 2)), 4)
        a, b, end = fields[1, 0].numpy()
        np.testing.assert_array_equal(cache["l0"][0, 1], [b, end])
        np.testing.assert_array_equal(cache["mlp"][0, 0], [a + 1, end + 1])
        np.testing.assert_array_equal(cache["internal"][0, 0], [a + 4, a + end + 5])
        np.testing.assert_array_equal(cache["opposite"][0, 0], [b + 4, b + end + 5])
        np.testing.assert_array_equal(cache["late"][0, 1], [a + b + 5, a + b + end + 6])
        np.testing.assert_array_equal(
            cache["plain"][0, 1], [(a + 4 + a + b + 5) / 2, a + b + end + 6]
        )
        np.testing.assert_array_equal(
            cache["removed"][0, 1], [(a + b) / 2 + 4, (a + b) / 2 + end + 5]
        )
        np.testing.assert_array_equal(
            cache["editNew"][mask], cache["opposite"][2:][mask]
        )
        np.testing.assert_array_equal(
            cache["editNew"][~mask], cache["internal"][2:][~mask]
        )
        np.testing.assert_array_equal(cache["editUndo"], cache["internal"][2:])
        np.testing.assert_array_equal(cache["editAgain"], cache["editNew"])

    def test_reject_unrelated_changes(self):
        fields, info, mask, revisions = self.inputs()
        revisions[1][0, 0, 3] = 1
        with self.assertRaises(ValueError):
            d.panel(FakeNet(), fields, info, mask, revisions)
        fields, info, mask, revisions = self.inputs()
        revisions[1][2, 1, 0] ^= 1
        with self.assertRaises(ValueError):
            d.panel(FakeNet(), fields, info, mask, revisions)

    def test_exact_replay_includes_sign_of_zero(self):
        self.assertFalse(d.same(torch.tensor([0.0]), torch.tensor([-0.0])))


if __name__ == "__main__":
    unittest.main()

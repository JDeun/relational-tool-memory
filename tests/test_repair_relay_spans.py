"""Synthetic token offsets for both option placements and boundary failures."""

import re
import unittest

import rtm_repair_relay_spans as spans
import torch


def prompt(a="take first", b="take last"):
    return f"기록을 읽으세요.\nQuestion?\nA. {a}\nB. {b}\nAnswer:"


class Tokens:
    def __init__(self, merge=True, mutate=None):
        self.merge, self.mutate = merge, mutate

    def __call__(self, s, *, return_offsets_mapping, return_tensors):
        assert return_offsets_mapping and return_tensors == "pt"
        pattern = r" ?\S+|\n" if self.merge else r"\S+"
        offsets = [(0, 0), *(m.span() for m in re.finditer(pattern, s))]
        if self.mutate is not None:
            self.mutate(s, offsets)
        return {
            "input_ids": torch.arange(len(offsets))[None],
            "offset_mapping": torch.tensor([offsets]),
            "attention_mask": torch.ones(1, len(offsets), dtype=torch.long),
        }


def batch(tok, texts):
    rows = [tok(s, return_offsets_mapping=True, return_tensors="pt") for s in texts]
    return torch.cat([r["input_ids"] for r in rows]), rows


class RelaySpans(unittest.TestCase):
    def test_canonical_placement_with_and_without_leading_spaces(self):
        a, b = "첫 번째 기능", "compute value!"
        texts = [prompt(a, b), prompt(b, a)]
        for merge in (True, False):
            tok = Tokens(merge)
            ids, rows = batch(tok, texts)
            mask = spans.masks(tok, texts, torch.tensor([0, 1]), ids)
            self.assertEqual(mask.shape, (2, 2, ids.shape[1]))
            self.assertEqual(mask.dtype, torch.bool)
            self.assertEqual(mask.device, ids.device)
            self.assertFalse(mask[:, :, 0].any())
            self.assertFalse((mask[:, 0] & mask[:, 1]).any())
            for i, s in enumerate(texts):
                for axis, expected in enumerate([a, b]):
                    selected = rows[i]["offset_mapping"][0, mask[i, axis]].tolist()
                    actual = [s[start:stop].strip() for start, stop in selected]
                    self.assertEqual(actual, expected.split())

    def test_crossings_gaps_overlap_and_missing_content(self):
        def replace(offset):
            def edit(s, offsets):
                lo = s.index("take first")
                k = offsets.index((lo - 1, lo + 4))
                offset(lo, k, offsets)

            return edit

        for mode in ("heading", "gap", "overlap", "newline", "missing", "invalid"):
            with self.subTest(mode=mode):

                def mutation(lo, k, offsets, mode=mode):
                    if mode == "heading":
                        offsets[k] = (lo - 2, lo + 4)
                    elif mode == "gap":
                        offsets[k] = (lo + 1, lo + 4)
                    elif mode == "overlap":
                        offsets[k + 1] = (lo + 3, lo + 10)
                    elif mode == "newline":
                        offsets[k + 1] = (lo + 4, lo + 11)
                    elif mode == "missing":
                        offsets[k + 1] = (0, 0)
                    else:
                        offsets[0] = (-1, 0)

                tok = Tokens(mutate=replace(mutation))
                texts = [prompt()]
                ids, _ = batch(tok, texts)
                with self.assertRaises(ValueError):
                    spans.masks(tok, texts, [0], ids)

    def test_bad_inputs_and_multiple_headers(self):
        tok = Tokens()
        texts = [prompt()]
        ids, _ = batch(tok, texts)
        for orders, tokens in (
            ([0], ids + 1),
            ([0], ids[:, :-1]),
            ([0], ids.float()),
            ([], ids),
            ([2], ids),
            ([0.5], ids),
        ):
            with self.assertRaises(ValueError):
                spans.masks(tok, texts, orders, tokens)
        for s in (
            prompt(""),
            prompt("x", "x"),
            prompt("name\nA. extra"),
            prompt("name\nB. extra"),
            prompt() + " A",
            prompt().replace("B.", "C."),
        ):
            with self.assertRaises(ValueError):
                spans.masks(tok, [s], [0], ids)

    def test_padding_is_not_content(self):
        tok = Tokens()
        texts = [prompt()]
        ids, rows = batch(tok, texts)
        rows[0]["attention_mask"][0, -1] = 0
        with self.assertRaises(ValueError):
            spans.masks(lambda *args, **kwargs: rows[0], texts, [0], ids)


if __name__ == "__main__":
    unittest.main()

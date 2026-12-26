"""Synthetic checks of the departure platform panel and token boundaries."""

import re
import unittest
from collections import Counter
from types import SimpleNamespace

import numpy as np
import rtm_repair_memodayplatform_text as prompts
from rtm_repair_memodaytransfer_text import general as control


class Tokenizer:
    """One token per input piece makes boundaries around digits observable."""

    def __init__(self):
        self.pieces = [""]

    def __call__(self, text, *, add_special_tokens):
        if text not in self.pieces:
            self.pieces.append(text)
        ids = [0] if add_special_tokens else []
        return SimpleNamespace(input_ids=ids + [self.pieces.index(text)])

    def decode(self, ids):
        return "".join(self.pieces[k] for k in ids)


class PlatformTextTest(unittest.TestCase):
    def setUp(self):
        self.tok = Tokenizer()

    def test_unambiguous_donors_and_fixed_choice_position(self):
        texts = set()
        for i in range(64):
            labels = ("JL", "PT", "UW", "BZ")[i // 16]
            ids, positions, dest = prompts.prefix(self.tok, np.int64(i))
            text = self.tok.decode(ids)
            self.assertEqual(ids.count(0), 1)
            self.assertEqual(dest, len(ids) - 1)
            self.assertEqual(self.tok.decode([ids[dest]]), "?")
            self.assertEqual(self.tok.decode([ids[p] for p in positions]), labels)
            self.assertEqual(positions[0] > positions[1], bool(i % 2))
            self.assertNotRegex(text, r"[0-9]|[A-Z][가-힣]")
            self.assertEqual("열차" in text, bool(i // 8 % 2))
            self.assertEqual(
                re.findall(r"\b[A-Z]\b", text), list(labels[::-1] if i % 2 else labels)
            )
            texts.add(text)
            for bit in (0, 1):
                branch, donors, last = prompts.prefix(self.tok, i, bit)
                self.assertEqual((donors, last), (positions, dest))
                self.assertEqual(branch[:-1], ids[:-1])
                self.assertEqual(branch[-1], ids[positions[bit]])
        self.assertEqual(len(texts), 16)

    def test_platform_and_source_order_balance(self):
        for family in range(8):
            labels = ("JL", "PT", "UW", "BZ")[family // 2]
            for j in range(4):
                counts = Counter()
                for i in range(8 * family, 8 * family + 8):
                    pair = np.array([i % 8, (i + j + 1) % 8])
                    ids = prompts.suffix(self.tok, i, j, pair)
                    text = self.tok.decode(ids)
                    self.assertIn("승강장" if family % 2 else "platform", text)
                    self.assertNotIn(0, ids)
                    self.assertEqual(self.tok.decode(ids[-1:]), ":")
                    self.assertEqual(ids, prompts.suffix(self.tok, i ^ 1, j, pair))
                    reverse = (i // 2 + j) % 2
                    order = (1, 0) if reverse else (0, 1)
                    displayed = [(labels[k], str(pair[k] + 1)) for k in order]
                    self.assertEqual(re.findall(r"\n([A-Z]): ([1-8])", text), displayed)
                    pieces = [self.tok.decode([p]) for p in ids]
                    self.assertEqual(
                        [x for x in pieces if re.fullmatch("[A-Z1-8]", x)],
                        [p for item in displayed for p in item],
                    )
                    counts[i % 2, reverse] += 1
                self.assertEqual(sorted(counts.values()), [2] * 4)

    def test_unchanged_arithmetic(self):
        for i in range(64):
            self.assertEqual(prompts.general(self.tok, i), control(self.tok, i))

    def test_invalid_platforms_and_tokens(self):
        for i, bit in ((64, None), (-1, 1), (2, 2), (True, 0)):
            with self.assertRaises(ValueError):
                prompts.prefix(self.tok, i, bit)
        for j, pair in ((4, [1, 0]), (0, [1]), (1, [-1, 4]), (1, [5, 5]), (3, [8, 2])):
            with self.assertRaises(ValueError):
                prompts.suffix(self.tok, 0, j, pair)
        self.tok.decode = lambda ids: "?"
        with self.assertRaises(ValueError):
            prompts.prefix(self.tok, 0)
        with self.assertRaises(ValueError):
            prompts.suffix(self.tok, 0, 0, [4, 7])

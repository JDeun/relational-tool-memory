"""Synthetic token boundaries and source symmetry for the meeting-room panel."""

import re
import unittest
from collections import Counter
from types import SimpleNamespace

import numpy as np
import rtm_repair_memodaypush_text as prompts
from rtm_repair_memodaytransfer_text import general as prior_general


class Tokenizer:
    """Merge each piece into one token to catch merged labels and digits."""

    def __init__(self):
        self.pieces = [""]

    def __call__(self, text, *, add_special_tokens):
        if text not in self.pieces:
            self.pieces.append(text)
        ids = [0] if add_special_tokens else []
        return SimpleNamespace(input_ids=ids + [self.pieces.index(text)])

    def decode(self, ids):
        return "".join(self.pieces[k] for k in ids)


class PushTextTest(unittest.TestCase):
    def test_donors_and_explicit_branches(self):
        tok = Tokenizer()
        templates = set()
        for i in range(64):
            labels = ("CD", "EF", "GH", "RS")[i // 16]
            ids, donors, dest = prompts.prefix(tok, np.int64(i))
            text = tok.decode(ids)
            if i % 8 == 0:
                templates.add(text)
            self.assertEqual(ids.count(0), 1)
            self.assertEqual(dest, len(ids) - 1)
            self.assertEqual(tok.decode(ids[-1:]), "?")
            self.assertEqual(tok.decode([ids[p] for p in donors]), labels)
            self.assertEqual(donors[0] > donors[1], bool(i % 2))
            self.assertNotRegex(text, r"[0-9]|[A-Z][가-힣]")
            self.assertEqual("회의" in text, bool(i // 8 % 2))
            self.assertEqual(
                re.findall(r"\b[A-Z]\b", text), list(labels[::-1] if i % 2 else labels)
            )
            for bit in (0, 1):
                active, positions, last = prompts.prefix(tok, i, bit)
                self.assertEqual((positions, last), (donors, dest))
                self.assertEqual(active[:-1], ids[:-1])
                self.assertEqual(active[last], ids[donors[bit]])
        self.assertEqual(len(templates), 8)

    def test_suffix_is_balanced_and_distinct_from_the_donor_order(self):
        tok = Tokenizer()
        for family in range(8):
            labels = ("CD", "EF", "GH", "RS")[family // 2]
            for j in range(4):
                counts = Counter()
                for i in range(family * 8, family * 8 + 8):
                    pair = np.array([i % 8, (i + j + 1) % 8])
                    ids = prompts.suffix(tok, i, j, pair)
                    text = tok.decode(ids)
                    self.assertNotIn(0, ids)
                    self.assertEqual(tok.decode(ids[-1:]), ":")
                    self.assertEqual("회의실" in text, bool(family % 2))
                    reverse = (i // 2 + j) % 2
                    order = (1, 0) if reverse else (0, 1)
                    expected = [(labels[k], str(pair[k] + 1)) for k in order]
                    self.assertEqual(re.findall(r"\n([A-Z]): ([1-8])", text), expected)
                    actual = [
                        tok.decode([p])
                        for p in ids
                        if re.fullmatch("[A-Z1-8]", tok.decode([p]))
                    ]
                    self.assertEqual(actual, [x for label in expected for x in label])
                    counts[(i % 2, reverse)] += 1
                    self.assertEqual(ids, prompts.suffix(tok, i ^ 1, j, pair))
                self.assertEqual(sorted(counts.values()), [2] * 4)

    def test_arithmetic_control_is_unchanged(self):
        tok = Tokenizer()
        for i in range(64):
            self.assertEqual(prompts.general(tok, i), prior_general(tok, i))

    def test_reject_invalid_sources_rooms_and_tokens(self):
        tok = Tokenizer()
        for i, bit in ((64, None), (-1, 0), (1, 2), (True, 0)):
            with self.assertRaises(ValueError):
                prompts.prefix(tok, i, bit)
        for j, pair in ((4, [1, 2]), (1, [5, 5]), (0, [1, 8]), (0, [1]), (0, [1, -1])):
            with self.assertRaises(ValueError):
                prompts.suffix(tok, 0, j, pair)
        tok.decode = lambda ids: "?"
        with self.assertRaises(ValueError):
            prompts.prefix(tok, 0)
        with self.assertRaises(ValueError):
            prompts.suffix(tok, 0, 0, [1, 2])

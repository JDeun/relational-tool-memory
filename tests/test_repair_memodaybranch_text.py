"""Check every bilingual branch with a tokenizer that merges adjacent pieces."""

import re
import unittest
from types import SimpleNamespace

import numpy as np
from rtm_repair_memodaybranch_text import general, prefix, suffix


class Tokenizer:
    """One token per call, forcing the caller to separate labels and digits."""

    def __init__(self):
        self.vocab = [""]
        self.specials = []

    def __call__(self, text, *, add_special_tokens):
        self.specials.append(add_special_tokens)
        if text not in self.vocab:
            self.vocab.append(text)
        return SimpleNamespace(
            input_ids=([0] if add_special_tokens else []) + [self.vocab.index(text)]
        )

    def decode(self, ids):
        return "".join(self.vocab[k] for k in ids)


def korean(text):
    return any("가" <= c <= "힣" for c in text)


class BranchTextTest(unittest.TestCase):
    def test_only_destination_varies(self):
        tok = Tokenizer()
        for i in range(64):
            neutral, donors, dest = prefix(tok, i)
            self.assertEqual(dest, len(neutral) - 1)
            self.assertEqual(neutral.count(0), 1)
            self.assertEqual(tok.decode([neutral[dest]]), "?")
            self.assertEqual(tok.decode([neutral[p] for p in donors]), "AB")
            self.assertEqual(donors[0] > donors[1], bool(i % 2))
            self.assertLess(max(donors), dest)
            self.assertEqual(korean(tok.decode(neutral)), bool(i // 8 % 2))
            for bit in (0, 1):
                explicit, positions, end = prefix(tok, np.int64(i), bit)
                self.assertEqual((positions, end), (donors, dest))
                self.assertEqual(explicit[:-1], neutral[:-1])
                self.assertEqual(explicit[-1], neutral[donors[bit]])
        self.assertEqual(sum(tok.specials), 64 * 3)

    def test_display_reversal_preserves_the_source_mapping(self):
        tok = Tokenizer()
        for i in range(64):
            for j in range(4):
                pair = np.array([i % 8, (i + j + 1) % 8])
                ids = suffix(tok, i, j, pair)
                text = tok.decode(ids)
                self.assertEqual(korean(text), bool(i // 8 % 2))
                self.assertEqual(tok.decode(ids[-1:]), ":")
                shown = [
                    tok.decode([k])
                    for k in ids
                    if re.fullmatch("[AB1-8]", tok.decode([k]))
                ]
                expected = ["A", str(1 + pair[0]), "B", str(1 + pair[1])]
                if (i // 2 + j) % 2:
                    expected = expected[2:] + expected[:2]
                self.assertEqual(shown, expected)
                self.assertEqual(re.findall("[AB1-8]", text), expected)
        self.assertFalse(any(tok.specials))

    def test_arithmetic_is_independent_and_balanced(self):
        tok = Tokenizer()
        for family in range(8):
            results = []
            for i in range(8 * family, 8 * family + 8):
                ids, expected = general(tok, i)
                text = tok.decode(ids)
                self.assertNotRegex(text, "[AB]")
                self.assertEqual(korean(text), bool(family % 2))
                self.assertEqual(tok.decode(ids[-1:]), ":")
                a, op, b = re.search(r"([1-8]) ([+-]) ([1-8]):$", text).groups()
                value = int(a) + int(b) if op == "+" else int(a) - int(b)
                self.assertEqual(value, expected + 1)
                results.append(expected)
            self.assertEqual(sorted(results), list(range(8)))
        self.assertFalse(any(tok.specials))

    def test_reject_bad_inputs(self):
        tok = Tokenizer()
        for i in (-1, True, 64, 1.5):
            with self.assertRaises(ValueError):
                prefix(tok, i)
        with self.assertRaises(ValueError):
            prefix(tok, 2, 2)
        with self.assertRaises(ValueError):
            suffix(tok, 0, 4, [0, 1])
        with self.assertRaises(ValueError):
            suffix(tok, 0, 1, [8, 1])
        tok.decode = lambda ids: "bad"
        with self.assertRaises(ValueError):
            prefix(tok, 0)

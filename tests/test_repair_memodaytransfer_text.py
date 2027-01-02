"""Check all bilingual locker templates without a model or real observations."""

import re
import unittest
from collections import Counter
from types import SimpleNamespace

import numpy as np
from rtm_repair_memodaytransfer_text import general, prefix, suffix


class Tokenizer:
    """Each piece is one token, so a merged digit or letter fails the tests."""

    def __init__(self):
        self.pieces = [""]

    def __call__(self, text, *, add_special_tokens):
        if text not in self.pieces:
            self.pieces.append(text)
        return SimpleNamespace(
            input_ids=[0] * int(add_special_tokens) + [self.pieces.index(text)]
        )

    def decode(self, ids):
        return "".join(self.pieces[k] for k in ids)


class TransferTextTest(unittest.TestCase):
    def setUp(self):
        self.tok = Tokenizer()

    def test_donors_and_visible_branches(self):
        for i in range(64):
            labels = ("XY", "KP", "MN", "VW")[i // 16]
            ids, donor, dest = prefix(self.tok, np.int64(i))
            line = self.tok.decode(ids)
            self.assertEqual(ids[0], 0)
            self.assertEqual(ids.count(0), 1)
            self.assertEqual(dest, len(ids) - 1)
            self.assertEqual(self.tok.decode([ids[dest]]), "?")
            self.assertEqual(self.tok.decode([ids[d] for d in donor]), labels)
            self.assertEqual(donor[0] > donor[1], bool(i % 2))
            self.assertEqual("도구" in line, bool(i // 8 % 2))
            self.assertNotRegex(line, r"(?i:delivery)|배송|[0-9]")
            for bit in (0, 1):
                branch, positions, end = prefix(self.tok, i, bit)
                self.assertEqual((positions, end), (donor, dest))
                self.assertEqual(branch[:-1], ids[:-1])
                self.assertEqual(branch[-1], ids[donor[bit]])

    def test_locker_numbers_and_crossed_display_orders(self):
        for family in range(8):
            labels = ("XY", "KP", "MN", "VW")[family // 2]
            for j in range(4):
                orders = Counter()
                for i in range(family * 8, family * 8 + 8):
                    pair = np.array([i % 8, (i + j + 1) % 8])
                    ids = suffix(self.tok, i, j, pair)
                    text = self.tok.decode(ids)
                    self.assertNotIn(0, ids)
                    self.assertEqual(self.tok.decode(ids[-1:]), ":")
                    self.assertNotRegex(text, r"(?i:delivery)|배송")
                    self.assertEqual("보관함" in text, bool(family % 2))
                    symbols = [self.tok.decode([k]) for k in ids]
                    found = [
                        s for s in symbols if len(s) == 1 and s in labels + "12345678"
                    ]
                    expected = [
                        labels[0],
                        str(pair[0] + 1),
                        labels[1],
                        str(pair[1] + 1),
                    ]
                    reverse = (i // 2 + j) % 2
                    if reverse:
                        expected = expected[2:] + expected[:2]
                    self.assertEqual(found, expected)
                    orders[i % 2, reverse] += 1
                self.assertEqual(sorted(orders.values()), [2, 2, 2, 2])

    def test_arithmetic(self):
        for family in range(8):
            outcomes = []
            for i in range(family * 8, family * 8 + 8):
                ids, result = general(self.tok, i)
                self.assertNotIn(0, ids)
                text = self.tok.decode(ids)
                self.assertEqual(self.tok.decode(ids[-1:]), ":")
                self.assertEqual(bool(re.search("[가-힣]", text)), bool(family % 2))
                self.assertNotRegex(text, r"(?i:locker|tool)|도구|보관함")
                a, op, b = re.search(
                    r"([1-8]) ([+-]) ([1-8])\n(?:결과|Result):$", text
                ).groups()
                outcome = int(a) + int(b) if op == "+" else int(a) - int(b)
                self.assertEqual(outcome, result + 1)
                outcomes.append(result)
            self.assertEqual(sorted(outcomes), list(range(8)))

    def test_reject_bad_indices_and_tokenization(self):
        with self.assertRaises(ValueError):
            prefix(self.tok, 64)
        with self.assertRaises(ValueError):
            prefix(self.tok, 7, 2)
        for pair in ([5, 5], [1, 8], [-1, 2], [0]):
            with self.assertRaises(ValueError):
                suffix(self.tok, 1, 0, pair)
        with self.assertRaises(ValueError):
            suffix(self.tok, 7, 4, [1, 3])
        self.tok.decode = lambda ids: "?"
        with self.assertRaises(ValueError):
            prefix(self.tok, 0)

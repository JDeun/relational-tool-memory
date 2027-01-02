"""Check all four wording and alphabet combinations with synthetic tokens."""

import unittest
from types import SimpleNamespace

import rtm_repair_memodaybranch_text as delivery
import rtm_repair_memodaytransfer_text as locker
from rtm_repair_memodayfactor_text import Prompts


class Tokenizer:
    """Use either single characters or a merged token for each input piece."""

    def __init__(self, merge=False):
        self.merge = merge
        self.vocab = [""]

    def __call__(self, text, *, add_special_tokens):
        ids = [0] if add_special_tokens else []
        for piece in [text] if self.merge else text:
            if piece not in self.vocab:
                self.vocab.append(piece)
            ids.append(self.vocab.index(piece))
        return SimpleNamespace(input_ids=ids)

    def decode(self, ids):
        return "".join(self.vocab[k] for k in ids)


class FactorTextTest(unittest.TestCase):
    def test_original_renderers_match_token_for_token(self):
        for tok in (Tokenizer(), Tokenizer(merge=True)):
            for wording, original in enumerate((delivery, locker)):
                render = Prompts(wording, wording)
                for i in range(64):
                    for bit in (None, 0, 1):
                        self.assertEqual(
                            render.prefix(tok, i, bit), original.prefix(tok, i, bit)
                        )
                    for j in range(4):
                        pair = [i % 8, (i + j + 1) % 8]
                        self.assertEqual(
                            render.suffix(tok, i, j, pair),
                            original.suffix(tok, i, j, pair),
                        )
                    self.assertEqual(render.general(tok, i), original.general(tok, i))

    def test_only_donor_and_choice_tokens_change(self):
        tok = Tokenizer()
        for wording in range(2):
            ab, other = Prompts(wording, 0), Prompts(wording, 1)
            for i in range(64):
                labels = ("XY", "KP", "MN", "VW")[i // 16]
                self.assertEqual(ab.general(tok, i), other.general(tok, i))
                for bit in (None, 0, 1):
                    ids, donors, dest = ab.prefix(tok, i, bit)
                    crossed, positions, end = other.prefix(tok, i, bit)
                    self.assertEqual((positions, end), (donors, dest))
                    self.assertEqual(len(ids), len(crossed))
                    self.assertEqual(tok.decode([ids[p] for p in donors]), "AB")
                    self.assertEqual(tok.decode([crossed[p] for p in donors]), labels)
                    self.assertEqual(
                        tok.decode([crossed[end]]), "?" if bit is None else labels[bit]
                    )
                    expected = set(donors) if bit is None else {*donors, dest}
                    self.assertEqual(
                        {p for p in range(len(ids)) if ids[p] != crossed[p]}, expected
                    )

    def test_only_isolated_suffix_labels_change(self):
        tok = Tokenizer()
        for wording in range(2):
            ab, other = Prompts(wording, 0), Prompts(wording, 1)
            for i in range(64):
                labels = ("XY", "KP", "MN", "VW")[i // 16]
                for j in range(4):
                    pair = [i % 8, (i + j + 1) % 8]
                    ids = ab.suffix(tok, i, j, pair)
                    crossed = other.suffix(tok, i, j, pair)
                    self.assertEqual(len(ids), len(crossed))
                    diffs = [p for p in range(len(ids)) if ids[p] != crossed[p]]
                    self.assertEqual(len(diffs), 2)
                    order = (1, 0) if (i // 2 + j) % 2 else (0, 1)
                    for p, k in zip(diffs, order, strict=True):
                        self.assertEqual(
                            tok.decode(ids[p : p + 4]), f"{'AB'[k]}: {pair[k] + 1}"
                        )
                        self.assertEqual(
                            tok.decode(crossed[p : p + 4]),
                            f"{labels[k]}: {pair[k] + 1}",
                        )

    def test_validation_preserves_wording_specific_constraints(self):
        tok = Tokenizer()
        for args in ((True, 0), (-1, 1), (0, 2), (1, 0.5)):
            with self.assertRaises(ValueError):
                Prompts(*args)
        for symbols in range(2):
            with self.assertRaises(ValueError):
                Prompts(1, symbols).suffix(tok, 3, 2, [3, 3])
            Prompts(0, symbols).suffix(tok, 3, 2, [3, 3])
        with self.assertRaises(ValueError):
            Prompts(1, 0).prefix(tok, 64)
        with self.assertRaises(ValueError):
            Prompts(0, 1).prefix(tok, 0, 2)
        tok.decode = lambda ids: "?"
        with self.assertRaises(ValueError):
            Prompts(0, 1).suffix(tok, 0, 0, [1, 2])

"""Synthetic BPE boundaries, unequal reports and single-report prompt replay."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from rtm_repair_memodaydory_isolate_tokens import select, verify
from rtm_repair_memodaydory_routespans import locate
from torch.nn.utils.rnn import pad_sequence

HEADER = "Answer Yes or No.\nRecord A: "
SECOND = "\nRecord B: "
CHOICE = "\nUse only record "


class MockTokenizer:
    def __init__(self, merge=None):
        self.merge = merge

    def encode(self, source, *, add_special_tokens=False):
        if add_special_tokens:
            raise AssertionError("Unexpected automatic special tokens")
        offsets = [(i, i + 1) for i in range(len(source))]
        for prefix in (HEADER, SECOND):
            if source.startswith(prefix):
                n = len(prefix)
                offsets[n - 1 : n + 1] = [(n - 1, n + 1)]
        if self.merge and source.startswith(CHOICE + self.merge):
            j = len(CHOICE)
            offsets[j : j + 2] = [(j, j + 2)]
        ids = [
            ord(source[a]) + 2
            if b == a + 1
            else 100000 + ord(source[a]) + ord(source[b - 1])
            for a, b in offsets
        ]
        return SimpleNamespace(ids=ids, offsets=offsets)


def fixture(mock, pairs=4):
    text = np.array(
        [
            ["가?", "동", "서쪽"],
            ["q?", "longer", "z"],
            ["q2?", "one", "one"],
            ["q3?", "x y", "y x"],
        ][:pairs]
    )
    rows, marks = [], []
    for q, a, b in text:
        left = [1] + mock.encode(HEADER + a).ids
        reports = left + mock.encode(SECOND + b).ids
        ends = [len(left) - 1, len(reports) - 1]
        for letter in "AB":
            suffix = mock.encode(
                CHOICE + letter + ".\nQuestion: " + q + "\nAnswer:"
            ).ids
            rows.append(torch.tensor(reports + suffix))
            marks.append([len(rows[-1]) - 1, *ends])
            ends.reverse()
    tokens = pad_sequence(rows, batch_first=True)
    marks = torch.tensor(marks)
    return text, tokens, marks, locate(mock, text, tokens, marks)


class IsolateTokens(unittest.TestCase):
    def test_exact_ids_marks_and_no_mutation(self):
        for merged in (None, "A", "B"):
            with self.subTest(merged=merged):
                mock = MockTokenizer(merged)
                text, tokens, marks, spans = fixture(mock)
                original = [x.clone() for x in (tokens, marks, spans)]
                ids, loc = select(tokens, marks, spans)
                verify(mock, text, tokens, marks, spans)
                for x, y in zip(original, (tokens, marks, spans), strict=True):
                    self.assertTrue(torch.equal(x, y))
                for x in (ids, loc):
                    self.assertEqual(x.device.type, "cpu")
                    self.assertEqual(x.dtype, torch.long)
                self.assertEqual(ids.shape, (8, int(loc[:, 0].max()) + 1))
                self.assertEqual(loc.shape, (8, 3))
                for i in range(len(tokens)):
                    a = i - i % 2
                    start, end = spans[i, 0]
                    front = int(spans[a, 0, 0])
                    cut = front + int(end - start) + 1
                    last = int(loc[i, 0])
                    self.assertEqual(loc[i, 1:].tolist(), [cut - 1, cut - 1])
                    self.assertTrue(torch.equal(ids[i, :front], tokens[a, :front]))
                    self.assertTrue(
                        torch.equal(ids[i, front:cut], tokens[i, start : end + 1])
                    )
                    suffix = tokens[a, marks[a, 2] + 1 : marks[a, 0] + 1]
                    self.assertTrue(torch.equal(ids[i, cut : last + 1], suffix))
                    self.assertFalse(ids[i, last + 1 :].any())
                self.assertTrue(torch.equal(ids[4], ids[5]))
                self.assertLess(int(loc[0, 0]), int(loc[1, 0]))
                self.assertGreater(int(loc[2, 0]), int(loc[3, 0]))

    def test_one_pair_and_context_sensitive_retokenization(self):
        mock = MockTokenizer()
        text, t, m, s = fixture(mock, 1)
        verify(mock, text, t, m, s)
        original = mock.encode

        def different(source, **kwargs):
            out = original(source, **kwargs)
            if source == HEADER + text[0, 2]:
                out.ids[-1] += 1
            return out

        with self.assertRaisesRegex(ValueError, "Single-report"):
            verify(SimpleNamespace(encode=different), text, t, m, s)
        for bad in (text[:, 1:], text.astype(object), text[:, [0, 2, 1]]):
            with self.assertRaises(ValueError):
                verify(mock, bad, t, m, s)

    def test_reject_invalid_pairs_and_ranges(self):
        _, t, m, s = fixture(MockTokenizer())
        for args in (
            (t[:3], m[:3], s[:3]),
            (t[:0], m[:0], s[:0]),
            (t.int(), m, s),
            (t, m.float(), s),
            (t, m, s.int()),
            (t, m[:, :2], s),
            (t, m, s[:, 0]),
            (t, m.flip(0), s),
            (t, m, s.flip(1)),
        ):
            with self.assertRaises(ValueError):
                select(*args)
        for where, value in (
            ((0, 0, 0), -1),
            ((0, 0, 0), int(s[0, 0, 1]) + 1),
            ((0, 1, 0), int(s[0, 0, 1])),
            ((0, 1, 1), int(m[0, 0])),
        ):
            bad = s.clone()
            bad[where] = value
            bad[1] = bad[0].flip(0)
            loc = m.clone()
            loc[:, 1:] = bad[:, :, 1]
            with self.assertRaises(ValueError):
                select(t, loc, bad)

    def test_tail_padding_and_report_tamper(self):
        mock = MockTokenizer()
        text, t, m, s = fixture(mock)
        for where in ((0, 0), (1, 2), (1, int(s[0, 1, 1])), (1, int(m[1, 0])), (0, -1)):
            bad = t.clone()
            bad[where] += 1
            with self.assertRaises(ValueError):
                select(bad, m, s)
        ident = t.clone()
        ident[1] = ident[0]
        with self.assertRaises(ValueError):
            select(ident, m, s)
        # Only a tokenizer can tell whether the differing token means A/B.
        bad = t.clone()
        bad[1, m[0, 2] + 1 + len(CHOICE)] += 1
        with self.assertRaisesRegex(ValueError, "original choice"):
            verify(mock, text, bad, m, s)
        bad = t.clone()
        bad[:2, m[0, 0] - 1] += 1
        with self.assertRaisesRegex(ValueError, "original choice"):
            verify(mock, text, bad, m, s)


if __name__ == "__main__":
    unittest.main()

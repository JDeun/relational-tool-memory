"""Synthetic single-report token splices and independent formula expectations."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_formula_tokens import augment, verify
    from rtm_repair_memodaydory_isolate_tokens import select
    from rtm_repair_memodaydory_unit_tokens import retokenize
    from torch.nn.utils.rnn import pad_sequence


class Pieces:
    def __init__(self):
        self.calls = []

    def encode(self, text, *, add_special_tokens=False):
        if add_special_tokens:
            raise AssertionError("No automatic special tokens")
        self.calls.append(text)
        return SimpleNamespace(ids=list(map(ord, text.replace(" > ", "▷"))))


RECORDS = [
    ("More than 0.25 h?", "Clock: 1234 min.", "Clock: 9 min."),
    ("지연이 0.25 s 미만인가요?", "시간은 250 ms입니다.", "시간은 170 ms입니다."),
    ("Is it less than 1.5 min?", "Took 92 s.", "Took 1 s."),
    ("너비가 3 m를 초과하나요?", "폭은 37 cm다.", "폭은 700 cm다."),
]
NORMAL = [
    "More than 15 min?",
    "지연이 250 ms 미만인가요?",
    "Is it less than 90 s?",
    "너비가 300 cm를 초과하나요?",
]
EXTRA = (
    "1234 > 15?",
    "9 > 15?",
    "250 < 250?",
    "170 < 250?",
    "92 < 90?",
    "1 < 90?",
    "37 > 300?",
    "700 > 300?",
)


def fixture(tok, records):
    """Build a synthetic two-report prompt and run both upstream transforms."""
    rows, marks, spans = [], [], []
    for _, a, b in records:
        pair = [1]
        bounds = []
        for name, report in (("Answer Yes or No.\nRecord A: ", a), ("\nRecord B: ", b)):
            pair.extend(tok.encode(name).ids)
            start = len(pair)
            pair.extend(tok.encode(report).ids)
            bounds.append((start, len(pair) - 1))
        for side in "AB":
            rows.append(torch.tensor(pair + [ord(side)]))
            marks.append((len(pair), bounds[0][1], bounds[1][1]))
            spans.append(bounds.copy())
            bounds.reverse()
    base = pad_sequence(rows, batch_first=True)
    q = tuple(row[0] for row in records)
    tokens, marks = retokenize(tok, q, base, torch.tensor(marks))
    return select(tokens, marks, torch.tensor(spans))


@unittest.skipIf(torch is None, "requires torch")
class FormulaTokens(unittest.TestCase):
    def setUp(self):
        self.tok = Pieces()
        self.ids, self.loc = fixture(self.tok, RECORDS)
        self.tok.calls.clear()

    def test_literal_suffixes_only_and_no_mutation(self):
        before = self.ids.clone(), self.loc.clone()
        out, marks = augment(self.tok, RECORDS, self.ids, self.loc)
        tails = [
            f"\nUse only record A.\nQuestion: {NORMAL[i // 2]}\n{expr}\nAnswer:"
            for i, expr in enumerate(EXTRA)
        ]
        self.assertEqual(self.tok.calls, tails)
        self.assertEqual(out.shape, (8, int(marks[:, 0].max()) + 1))
        for i, tail in enumerate(tails):
            prefix = int(self.loc[i, 1]) + 1
            suffix = Pieces().encode(tail).ids
            last = prefix + len(suffix) - 1
            self.assertEqual(marks[i].tolist(), [last, prefix - 1, prefix - 1])
            self.assertTrue(torch.equal(out[i, :prefix], self.ids[i, :prefix]))
            self.assertEqual(out[i, prefix : last + 1].tolist(), suffix)
            self.assertFalse(out[i, last + 1 :].any())
        verify(self.tok, RECORDS, out, marks)
        self.assertEqual(len(self.tok.calls), 8 + 2 * 8)
        out[0, 0] = 3
        marks[0, 1] = 0
        torch.testing.assert_close((self.ids, self.loc), before)

    def test_nonnumeric_question_kept_even_with_numbers_in_reports(self):
        for n in (1, 4):
            records = [("Is it enabled?", *r[1:]) for r in RECORDS[:n]] + RECORDS[n:]
            ids, loc = fixture(self.tok, records)
            self.tok.calls.clear()
            out, marks = augment(
                self.tok, records, torch.nn.functional.pad(ids, (0, 40)), loc
            )
            self.assertEqual(len(self.tok.calls), 8 - 2 * n)
            for i in range(n * 2):
                stop = int(loc[i, 0]) + 1
                self.assertTrue(torch.equal(ids[i, :stop], out[i, :stop]))
                self.assertTrue(torch.equal(loc[i], marks[i]))
            verify(self.tok, records, out, marks)

    def test_reject_invalid_or_ambiguous_measurements(self):
        q, a, b = RECORDS[0]
        invalid = [
            (q, a, item)
            for item in (
                "0 min",
                "1.5 min",
                "-10 min",
                "+1 min",
                "1  min",
                "2 min and 4 min",
                "10 s",
                "1 minute",
                "1 min/s",
                "10 h",
                "none",
                "3e2 min",
                "７ min",
            )
        ]
        invalid.extend(
            (question, a, b)
            for question in (
                "Is it 1 h?",
                "At least 1 h?",
                "Less than 1 h or more than 1 h?",
                "More than 1 h or less than that?",
                "More than 1 h or equal?",
                "Is it not more than 1 h?",
                "No less than 1 h?",
                "1 h more than that?",
                "1 h 초과 미만?",
                "1 h 이상?",
                "1 h 미만이 아닌가?",
                "1 h 초과하지 않나요?",
                "More than 0.01 h?",
                "More than 1 h/s?",
                "More than 0 h?",
            )
        )
        for bad in invalid:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                augment(self.tok, [bad, *RECORDS[1:]], self.ids, self.loc)

    def test_reject_tampered_report_formula_marks_and_padding(self):
        ids, loc = augment(self.tok, RECORDS, self.ids, self.loc)
        for i, j in ((0, 1), (2, int(loc[2, 1])), (4, int(loc[4, 0]) - 10), (5, -1)):
            bad = ids.clone()
            bad[i, j] += 1
            with self.assertRaises(ValueError):
                verify(self.tok, RECORDS, bad, loc)
        wrong = loc.clone()
        wrong[0, 1:] -= 1
        with self.assertRaises(ValueError):
            verify(self.tok, RECORDS, ids, wrong)
        with self.assertRaises(ValueError):
            verify(self.tok, RECORDS, torch.nn.functional.pad(ids, (0, 1)), loc)
        with self.assertRaises(ValueError):
            verify(self.tok, RECORDS[::-1], ids, loc)

    def test_bad_inputs_and_tokenizer(self):
        t, m = self.ids, self.loc
        for ids, loc in (
            (t.int(), m),
            (t, m.int()),
            (t[:6], m[:6]),
            (t, m[:, :2]),
            (t[:, :-10], m),
            (t, m[:, [1, 0, 1]]),
            (t, m + t.size(1)),
        ):
            with self.assertRaises(ValueError):
                augment(self.tok, RECORDS, ids, loc)
        for records in (None, RECORDS[:3], [("a", "b")] * 4, [("q", "a", " ")] * 4):
            with self.assertRaises(ValueError):
                augment(self.tok, records, t, m)
        for ids in (None, [], [True], [2**63], [-1], [2.5]):
            tok = Mock()
            tok.encode.return_value = SimpleNamespace(ids=ids)
            with self.assertRaises(ValueError):
                augment(tok, RECORDS, t, m)

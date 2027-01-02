"""Brief questions on synthetic English and Korean measurements only."""

import unittest
from unittest.mock import Mock

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_formula_tokens as formula
    from rtm_repair_memodaydory_brief_tokens import augment, verify
    from test_repair_memodaydory_formula_tokens import EXTRA, RECORDS, Pieces, fixture


@unittest.skipIf(torch is None, "requires torch")
class BriefTokens(unittest.TestCase):
    def setUp(self):
        self.tok = Pieces()
        self.ids, self.loc = fixture(self.tok, RECORDS)
        self.tok.calls.clear()

    def test_only_the_symbolic_line_and_fresh_padding(self):
        saved = self.ids.clone(), self.loc.clone()
        out, loc = augment(self.tok, RECORDS, self.ids, self.loc)
        tails = [f"\nUse only record A.\nQuestion: {q}\nAnswer:" for q in EXTRA]
        self.assertEqual(self.tok.calls, tails)
        self.assertEqual(out.shape, (8, int(loc[:, 0].max()) + 1))
        self.assertTrue(torch.equal(loc[:, 1:], self.loc[:, 1:]))
        for i, text in enumerate(tails):
            n = int(self.loc[i, 1]) + 1
            expected = Pieces().encode(text).ids
            stop = n + len(expected)
            self.assertTrue(torch.equal(out[i, :n], self.ids[i, :n]))
            self.assertEqual(out[i, n:stop].tolist(), expected)
            self.assertEqual(int(loc[i, 0]), stop - 1)
            self.assertFalse(out[i, stop:].any())
        verify(self.tok, RECORDS, out, loc)
        long, marks = formula.augment(self.tok, RECORDS, self.ids, self.loc)
        self.assertTrue((loc[:, 0] < marks[:, 0]).all())
        self.assertLess(out.size(1), long.size(1))
        with self.assertRaises(ValueError):
            verify(self.tok, RECORDS, long, marks)
        out[0, 1] += 1
        loc[0, 0] -= 1
        torch.testing.assert_close((self.ids, self.loc), saved)

    def test_non_numeric_rows_not_reencoded(self):
        records = [("Is it enabled?", *RECORDS[0][1:]), *RECORDS[1:]]
        ids, marks = fixture(self.tok, records)
        long, original = formula.augment(self.tok, records, ids, marks)
        self.tok.calls.clear()
        out, loc = augment(
            self.tok, records, torch.nn.functional.pad(ids, (0, 10)), marks
        )
        self.assertEqual(len(self.tok.calls), 6)
        for i in (0, 1):
            stop = int(marks[i, 0]) + 1
            self.assertTrue(torch.equal(loc[i], original[i]))
            self.assertTrue(torch.equal(out[i, :stop], long[i, :stop]))
            self.assertTrue(torch.equal(out[i, :stop], ids[i, :stop]))
        verify(self.tok, records, out, loc)

    def test_symbolic_suffix_can_exceed_normalized_question_length(self):
        # The report measurement is literal text, regardless of digit count.
        digits = "0123456789" * 4
        records = [("Less than 1 h?", f"{digits} min.", "6 min.")] * 4
        ids, marks = fixture(self.tok, records)
        self.tok.calls.clear()
        out, loc = augment(self.tok, records, ids, marks)
        self.assertTrue((loc[::2, 0] > marks[::2, 0]).all())
        self.assertTrue((loc[1::2, 0] < marks[1::2, 0]).all())
        self.assertEqual(
            self.tok.calls[0],
            f"\nUse only record A.\nQuestion: {digits} < 60?\nAnswer:",
        )
        verify(self.tok, records, out, loc)

    def test_grammar_and_units_fail_closed(self):
        q, a, b = RECORDS[0]
        for row in (
            ("More than 1 h or less than that?", a, b),
            ("No more than 1 h?", a, b),
            ("More than or equal to 1 h?", a, b),
            ("Is it 1 h?", a, b),
            ("1 h 초과하지 않나요?", a, b),
            ("1 h 미만 또는 초과?", a, b),
            ("1 h 이상인가요?", a, b),
            ("Less than 0.01 h?", a, b),
            (q, "1.2 min.", b),
            (q, "2 min then 4 min.", b),
            (q, "-3 min.", b),
            (q, "0 min.", b),
            (q, "3 ms.", b),
            (q, "  ", b),
            (q, a),
        ):
            for fn in (augment, verify):
                with (
                    self.subTest(row=row, fn=fn.__name__),
                    self.assertRaises(ValueError),
                ):
                    fn(self.tok, [row, *RECORDS[1:]], self.ids, self.loc)

    def test_verify_detects_tampering(self):
        out, loc = augment(self.tok, RECORDS, self.ids, self.loc)
        for i, pos in ((1, int(loc[1, 1])), (2, int(loc[2, 0]) - 10), (3, -1)):
            changed = out.clone()
            changed[i, pos] += 1
            with self.assertRaises(ValueError):
                verify(self.tok, RECORDS, changed, loc)
        changed = loc.clone()
        changed[2, 1:] -= 1
        for ids, marks in (
            (out, changed),
            (out, loc.int()),
            (out[:6], loc[:6]),
            (torch.nn.functional.pad(out, (0, 1)), loc),
        ):
            with self.assertRaises(ValueError):
                verify(self.tok, RECORDS, ids, marks)
        mock = Mock()
        mock.encode.return_value.ids = [-1]
        with self.assertRaises(ValueError):
            augment(mock, RECORDS, self.ids, self.loc)

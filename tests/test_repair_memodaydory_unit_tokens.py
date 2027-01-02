"""Synthetic quantities and arbitrary shared integer prefixes, with no panel data."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_unit_tokens import normalize, retokenize


class Pieces:
    """One token per character except a merged B and period."""

    def __init__(self):
        self.calls = []

    def encode(self, text, *, add_special_tokens):
        self.calls.append((text, add_special_tokens))
        return SimpleNamespace(ids=list(map(ord, text.replace("B.", "§"))))


ORIGINAL = ("  At 0.25 h? ", "약 1.5 min이면?", "0.001 s?", "No quantity here.")
CONVERTED = ("  At 15 min? ", "약 90 s이면?", "1 ms?", "No quantity here.")


def sample(questions):
    rows, marks = [], []
    for j, q in enumerate(questions):
        prefix = [1, 80 + j, 72, 42, 93, *range(110, 111 + j)]
        end = len(prefix) - 1
        for header, ends in (
            ("\nUse only record A.\nQuestion: ", [2, end]),
            ("\nUse only record §\nQuestion: ", [end, 2]),
        ):
            row = prefix + list(map(ord, header + q + "\nAnswer:"))
            rows.append(row)
            marks.append([len(row) - 1, *ends])
    width = max(map(len, rows))
    return torch.tensor([r + [0] * (width - len(r)) for r in rows]), torch.tensor(marks)


@unittest.skipIf(torch is None, "requires torch")
class UnitTokens(unittest.TestCase):
    def test_exact_single_replacement(self):
        for source, target in (
            ("2 h", "120 min"),
            (" 0.05 min...  ", " 3 s...  "),
            ("(0.029 s)?", "(29 ms)?"),
            ("봐도 1.25 m인가요?", "봐도 125 cm인가요?"),
            ("총3 h를 넘었나요?", "총180 min를 넘었나요?"),
            ("9007199254740993.01 m!", "900719925474099301 cm!"),
            ("  No numeric token.\n", "  No numeric token.\n"),
        ):
            with self.subTest(source=source):
                self.assertEqual(normalize(source), target)

    def test_refuse_ambiguous_or_nonintegral_values(self):
        for bad in (
            "0 h",
            "0.0 s",
            "-1 m",
            "−1 m",
            "+1 m",
            ".5 h",
            "3. s",
            "2e3 s",
            "0.01 h",
            "0.0001 s",
            "0.001 m",
            "0.1 min? 3 s?",
            "2 h plus 7",
            "1,200 s",
            "2h",
            "2  h",
            "2\th",
            "2\u00a0h",
            "3 H",
            "1 ms",
            "1 minX",
            "8 seconds",
            "8 km",
            "3",
            "３ s",
            "٤ m",
            "1 s²",
            42,
            None,
        ):
            with (
                self.subTest(bad=bad),
                self.assertRaises(ValueError if isinstance(bad, str) else TypeError),
            ):
                normalize(bad)

    def test_tail_only_conversion_and_padding(self):
        tokens, marks = sample(ORIGINAL)
        tokens = torch.nn.functional.pad(tokens, (0, 9))
        before = (tokens.clone(), marks.clone())
        encoder = Pieces()
        out, loc = retokenize(encoder, ORIGINAL, tokens, marks)
        torch.testing.assert_close((out, loc), sample(CONVERTED), rtol=0, atol=0)
        self.assertEqual(out.shape[1], int(loc[:, 0].max()) + 1)
        torch.testing.assert_close(loc[:, 1:], marks[:, 1:])
        self.assertEqual(len(encoder.calls), 8)
        for i, (s, flag) in enumerate(encoder.calls):
            self.assertIs(flag, False)
            self.assertEqual(
                s,
                "\nUse only record "
                + "AB"[i % 2]
                + ".\nQuestion: "
                + CONVERTED[i // 2]
                + "\nAnswer:",
            )
            stop = int(marks[i, 1:].max()) + 1
            torch.testing.assert_close(out[i, :stop], tokens[i, :stop])
        out[0, 0] = 0
        loc[0, 1] = 0
        torch.testing.assert_close((tokens, marks), before)

    def test_longer_new_suffix_and_unchanged_questions(self):
        for q, expected in (("1 s?", "1000 ms?"), ("단위 없음?", "단위 없음?")):
            tokens, marks = sample((q,) * 4)
            got = retokenize(Pieces(), (q,) * 4, tokens, marks)
            torch.testing.assert_close(got, sample((expected,) * 4))

    def test_reject_wrong_shapes_endpoints_and_prefixes(self):
        tokens, marks = sample(ORIGINAL)
        for t, m in (
            (tokens.int(), marks),
            (tokens, marks.float()),
            (tokens[:6], marks[:6]),
            (tokens[:, 0], marks),
            (tokens, marks[:, :2]),
            (tokens[:, :0], marks),
            (tokens, marks[:, [0, 2, 1]]),
        ):
            with self.assertRaises(ValueError):
                retokenize(Pieces(), ORIGINAL, t, m)
        for row, column, value in (
            (0, 0, tokens.size(1)),
            (0, 0, 5),
            (0, 1, 0),
            (1, 1, 4),
            (1, 2, 5),
        ):
            wrong = marks.clone()
            wrong[row, column] = value
            with self.assertRaises(ValueError):
                retokenize(Pieces(), ORIGINAL, tokens, wrong)
        for row, column, value in (
            (2, 0, 3),
            (0, 2, -1),
            (1, int(marks[0, 2]), 77),
            (1, -1, 99),
        ):
            wrong = tokens.clone()
            wrong[row, column] = value
            with self.assertRaises(ValueError):
                retokenize(Pieces(), ORIGINAL, wrong, marks)

    def test_bad_tokenizer_or_question_format(self):
        t, m = sample(ORIGINAL)
        for q in (list(ORIGINAL), ORIGINAL[:3], (" ",) * 4, (2,) * 4, ("0.01 h",) * 4):
            with self.assertRaises(ValueError):
                retokenize(Pieces(), q, t, m)
        for ids in ([], [-1], [True], [1.5], [2**63], None):
            tokenizer = Mock()
            tokenizer.encode.return_value = SimpleNamespace(ids=ids)
            with self.assertRaises(ValueError):
                retokenize(tokenizer, ORIGINAL, t, m)

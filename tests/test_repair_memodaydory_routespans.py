"""Synthetic tokenizer and prompts. No model or study material is loaded."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from rtm_repair_memodaydory_routespans import locate

HEAD = ("Answer Yes or No.\nRecord A: ", "\nRecord B: ")


class Mock:
    def __init__(self, mode="separate"):
        self.mode = mode

    def encode(self, source, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("Unexpected special tokens")
        prefix = next((p for p in HEAD if source.startswith(p)), None)
        offsets = [(i, i + 1) for i in range(len(source))]
        if prefix is not None:
            n = len(prefix)
            if self.mode == "space":
                offsets[n - 1 : n + 1] = [(n - 1, n + 1)]
            elif self.mode == "trim":
                del offsets[n - 1]
            elif self.mode == "split":
                offsets.insert(n, (n, n + 1))
            elif self.mode == "merge":
                offsets[n - 2 : n + 1] = [(n - 2, n + 1)]
        ids = [10 + sum(map(ord, source[a:b])) for a, b in offsets]
        if prefix == HEAD[1]:
            if self.mode == "missing":
                offsets.pop()
            elif self.mode == "empty":
                offsets[1] = (1, 1)
            elif self.mode == "order":
                offsets[1], offsets[2] = offsets[2], offsets[1]
            elif self.mode == "skip":
                offsets[1] = offsets[0]
            elif self.mode == "outside":
                offsets[-1] = (len(source) - 1, len(source) + 1)
            elif self.mode == "short":
                offsets[-1] = offsets[-2]
        return SimpleNamespace(ids=ids, offsets=offsets)


def prompts(mock, text):
    def encode(s):
        return mock.encode(s, add_special_tokens=False).ids

    ids, marks = [], []
    for q, r, s in text:
        a = [1] + encode(HEAD[0] + r)
        both = a + encode(HEAD[1] + s)
        ends = [len(a) - 1, len(both) - 1]
        for letter in "AB":
            suffix = "\nUse only record " + letter + ".\nQuestion: " + q + "\nAnswer:"
            ids.append(both + encode(suffix))
            marks.append([len(ids[-1]) - 1, *ends])
            ends.reverse()
    width = max(map(len, ids))
    return torch.tensor(
        [line + [0] * (width - len(line)) for line in ids]
    ), torch.tensor(marks)


class RouteSpans(unittest.TestCase):
    def setUp(self):
        self.text = np.array([["누구?", "가", "나비"], ["Then?", "equal", "equal"]])
        self.mock = Mock()
        self.ids, self.marks = prompts(self.mock, self.text)

    def test_content_boundaries_and_reversed_selection(self):
        for mode, delta, extra in (
            ("separate", 0, 0),
            ("space", -1, 0),
            ("trim", -1, 0),
            ("split", 0, 1),
        ):
            with self.subTest(mode=mode):
                mock = Mock(mode)
                out = locate(mock, self.text, *prompts(mock, self.text))
                self.assertEqual(out.shape, (4, 2, 2))
                self.assertEqual(out.dtype, torch.long)
                self.assertEqual(out.device.type, "cpu")
                for i, (_, a, b) in enumerate(self.text):
                    first = 1 + len(HEAD[0]) + delta
                    last = first + len(a) + extra - 1
                    start = last + 1 + len(HEAD[1]) + delta
                    spans = [[first, last], [start, start + len(b) + extra - 1]]
                    self.assertEqual(out[i * 2].tolist(), spans)
                    self.assertEqual(out[i * 2 + 1].tolist(), spans[::-1])

    def test_ambiguous_or_broken_offsets(self):
        for mode in ("merge", "missing", "empty", "order", "skip", "outside", "short"):
            mock = Mock(mode)
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                locate(mock, self.text, *prompts(mock, self.text))

    def test_ids_marks_and_padding(self):
        self.assertLess(self.marks[0, 0] + 1, self.ids.shape[1])
        for index in (0, 1, self.marks[0, 1], self.marks[0, 2], self.marks[0, 0], -1):
            ids = self.ids.clone()
            ids[0, index] += 1
            with self.subTest(index=index), self.assertRaises(ValueError):
                locate(self.mock, self.text, ids, self.marks)
        for column in range(3):
            marks = self.marks.clone()
            marks[1, column] -= 1
            with self.assertRaises(ValueError):
                locate(self.mock, self.text, self.ids, marks)
        for ids, marks in (
            (self.ids[:, :-1], self.marks),
            (self.ids, self.marks[:, [0, 2, 1]]),
            (self.ids[[1, 0, 2, 3]], self.marks[[1, 0, 2, 3]]),
        ):
            with self.assertRaises(ValueError):
                locate(self.mock, self.text, ids, marks)

    def test_bad_inputs(self):
        bad = self.text.copy()
        bad[1, 2] = " "
        for text in (
            bad,
            self.text[:0],
            self.text[:, :2],
            self.text.astype(object),
            self.text[::-1],
            self.text.reshape(-1),
        ):
            with self.assertRaises(ValueError):
                locate(self.mock, text, self.ids, self.marks)
        for ids, marks in (
            (self.ids.int(), self.marks),
            (self.ids, self.marks.float()),
            (self.ids[:2], self.marks),
            (self.ids, self.marks[:, :2]),
            (self.ids[None], self.marks[None]),
        ):
            with self.assertRaises(ValueError):
                locate(self.mock, self.text, ids, marks)


if __name__ == "__main__":
    unittest.main()

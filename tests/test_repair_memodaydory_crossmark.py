"""Small independent report edits and error checks, all fictional."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rtm_repair_memodaydory_crossmark as m
from rtm_repair_memodaydory_crossmark_check import _summarize


class Crossed(unittest.TestCase):
    def test_locations_are_independent(self):
        row = ("Is it blue?", "It is blue at 33 ms.", "It is red at 33 ms.")
        for p in (1, 2):
            for j in (1, 2):
                out = m.render(row, 0, p, j)
                self.assertEqual(out[0], row[0])
                self.assertTrue(out[p].startswith("Report: "))
                self.assertFalse(out[3 - p].startswith("Report: "))
                self.assertIn("34 ms", out[j])
                self.assertIn("33 ms", out[3 - j])
                self.assertEqual(m.render(out, 0, p, j, undo=True), row)
        self.assertEqual(m.render(row, 0, 0, 0), row)

    def test_undo(self):
        row = ("분류가 같은가요?", "표시 시간은 19 s입니다.", "표시 시간은 21 s입니다.")
        out = m.render(row, 1, 2, 1)
        self.assertEqual(out, (row[0], "표시 시간은 20 s입니다.", "보고서: " + row[2]))
        self.assertEqual(m.render(out, 1, 2, 1, undo=True), row)
        for args in ((1, 1, 2), (0, 2, 1)):
            with self.assertRaises(ValueError):
                m.render(out, *args, undo=True)

    def test_bad_changes(self):
        for text in (
            "no value",
            "1 cm or 2 cm",
            "99 ms",
            "Report: 20 cm",
            "02 cm",
            "12.1 cm",
        ):
            with self.assertRaises(ValueError):
                m.render(("Q?", text, "15 cm"), 0, 1, 1)
        for positions in ((0, 2), (True, 1), (1, 0), (2, 3)):
            with self.assertRaises(ValueError):
                m.render(("Q?", "11 cm", "15 cm"), 0, *positions)

    def test_counts(self):
        rows = np.array(
            [
                [0, 0, 0, 1, 2, 1, 1, 1, 0],
                [1, 0, 1, 1, 2, 1, 1, 0, 1],
                [2, 0, 2, 2, 2, 1, 1, 0, 0],
            ],
            dtype=np.int64,
        )
        self.assertEqual(m._count(rows), _summarize(rows.tolist()))
        self.assertEqual(m._count(rows[::-1]), m._count(rows))

    def test_integrity(self):
        with TemporaryDirectory() as f:
            folder = Path(f)
            (folder / "crossmark.json").write_text("{}")
            with self.assertRaises(ValueError):
                m.audit(folder, "wrong")

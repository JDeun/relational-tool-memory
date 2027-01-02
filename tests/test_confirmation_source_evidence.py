import tempfile
import unittest
from pathlib import Path

import rtm_carry_online_budget_confirmation_source_evidence as m


class Evidence(unittest.TestCase):
    def rows(self):
        return [
            {"values": {"parser": p, "dispatch": 0}}
            for p in [1, 1, 1, 0, 0, 1, 1, 1, 0, 1]
        ] + [
            {"values": {"parser": 1, "preview-dispatch": 0}},
            {"values": {"parser": 1, "dispatch": 0}},
        ]

    def test_counts(self):
        self.assertEqual(m.features(0, self.rows()), [0, 4, 2, 1, 0, 1, 1, 1])

    def test_diagnosis_and_restoration(self):
        for j in (8, 10, 11):
            rows = self.rows()
            rows[j]["values"]["dispatch" if j == 8 else "parser"] ^= 1
            with self.assertRaises(ValueError):
                m.features(0, rows)

    def test_raw(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "raw.gz"
            lock = m.archive(p, lambda i: [i], 3)
            self.assertEqual(list(m.records(p, 3)), [[0], [1], [2]])
            self.assertEqual(lock, m.archive(p, lambda i: [i], 3))
            with self.assertRaises(ValueError):
                m.archive(p, lambda i: [i + 1], 3)
            with self.assertRaises(ValueError):
                list(m.records(p, 2))

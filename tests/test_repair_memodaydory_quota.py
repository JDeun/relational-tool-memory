"""Toy data only, independent of model outputs or assignments."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_quota as q
import rtm_repair_memodaydory_quota_audit as audit


def example():
    rng = np.random.default_rng(42)
    layout = rng.permutation(32).reshape(8, 4)
    numeric = (layout // 2) % 2 == 0
    english = layout % 2 == 0
    flag = layout // 4 >= 2
    yes = rng.random((16, 2))[layout // 2] > 0.5
    s = rng.standard_normal((16, 8, 4, 2), dtype=np.float32)
    s[2, 0, 0] = np.array([-0.0, +0.0], np.float32)
    s[2, 0, 1] = np.float32([1.0, 1 + 2**-23])
    for row in range(8):
        for col in range(4):
            f = flag[row, col]
            for j, k, l in ((9, 7, 8), (10, 8, 7), (11, 4, 2), (12, 3, 2), (13, 5, 2)):
                s[j, row, col] = s[k if f else l, row, col]
            for j, k in ((14, 2), (15, 3)):
                v = s[k, row, col]
                avg = (v[0] + v[1]) / np.float32(2)
                s[j, row, col] = v - avg if f else avg
    return s, yes, layout, english, numeric, flag


class Limits(unittest.TestCase):
    def test_strict_enumeration(self):
        rng = np.random.default_rng(22)
        cells = rng.integers(0, 5, (2, 16, 6), dtype=np.int64)
        mask = np.arange(16) >= 4
        tab = q.enumerate_masks(cells, mask, 36)
        self.assertEqual(tab, q.independent(cells, mask, 36))
        self.assertEqual(tab["quota"]["count"], 784)
        self.assertEqual(tab["exchange"]["count"], 24)
        self.assertEqual(tab["all"]["sumHits"], int(cells[:, :, 0].sum()) * 32768)
        self.assertEqual(tab["all"]["maxHits"], int(cells[:, :, 0].max(0).sum()))

    def test_improving_a_switch_can_also_help_direct(self):
        cells = np.zeros((2, 16, 6), np.int64)
        cells[1, :12, :2] = 3
        mask = np.arange(16) < 12
        tab = q.enumerate_masks(cells, mask, 16)
        self.assertEqual(tab["all"]["maxHits"], 36)
        self.assertEqual(tab["all"]["maxLead"], 0)
        self.assertEqual(tab["quota"]["wins"], 0)
        self.assertEqual(tab["quota"]["atLeastObserved"], 1)
        self.assertEqual(tab["exchange"]["maxHits"], 33)
        self.assertEqual(tab["exchange"]["leadAtLeastObserved"], 24)

    def test_invalid_counts_or_type_imbalance(self):
        cells = np.full((2, 16, 6), 1, np.int64)
        mask = np.arange(16) < 12
        for c, m, b in (
            (cells.astype(float), mask, 1),
            (cells + 4, mask, 1),
            (cells, mask, True),
            (cells, mask, 65),
            (cells, np.arange(16) != 10, 1),
            (cells, mask.astype(int), 1),
        ):
            with self.assertRaises(ValueError):
                q.enumerate_masks(c, m, b)

    def test_grouped_ceilings_and_same_decisions(self):
        s, y, l, e, n, m = example()
        r = audit.analyze(s, y, l, e, n, m)
        hits = r["hits"]
        self.assertEqual(r["observedLead"], hits[9] - max(hits[:6] + hits[11:]))
        counts = list(r["upperHits"].values())
        self.assertEqual(counts, sorted(counts, reverse=True))
        self.assertGreaterEqual(counts[-1], hits[9])
        self.assertEqual(
            counts[0],
            int(
                ((s[7] > 0) == y).sum() + (((s[8] > 0) == y) & ((s[7] > 0) != y)).sum()
            ),
        )
        self.assertEqual(r["census"]["preserve"]["quota"]["count"], 784)
        self.assertGreaterEqual(
            r["census"]["preserve"]["quota"]["maxLead"], r["observedLead"]
        )
        self.assertEqual(r["census"]["recompute"]["floor"], max(hits[:6]))
        json.dumps(r, allow_nan=False)

    def test_detect_wrong_pairing_or_recalculation(self):
        for i in (9, 10, 11, 12, 13, 14, 15):
            data = example()
            data[0][i, 0, 0, 0] += 1
            with self.assertRaises(AssertionError):
                audit.paired(*data)
        for i in (1, 3, 4, 5):
            data = example()
            data[i][0, 0] = ~data[i][0, 0]
            with self.assertRaises(ValueError):
                audit.paired(*data)

    def test_require_original_replay_and_verified_grid(self):
        with TemporaryDirectory() as tmp, patch.object(audit, "NEW", Path("blocked")):
            folder = Path(tmp)
            with self.assertRaises(ValueError):
                audit.physical(folder, "aaa", "bbb")
            with patch.object(audit, "NEW", folder):
                with self.assertRaises(FileNotFoundError):
                    audit.physical(folder, "aaa", "bbb")
                for k in ("scores", "check", "detail"):
                    (folder / (k + ".json")).write_text("{}")
                with self.assertRaises(ValueError):
                    audit.physical(folder, "aaa", "bbb")

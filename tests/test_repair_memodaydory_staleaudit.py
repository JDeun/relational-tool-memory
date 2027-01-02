"""Only generated decisions and mock post-seal evidence for the source-swap audit."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import rtm_repair_memodaydory_staleaudit as st


class Replay(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.layout = np.random.default_rng(42).permutation(32).reshape(8, 4)
        truth = np.tile(
            [[True, False], [True, False], [False, False], [False, False]], (8, 1)
        )
        p = np.tile(truth, (24, 1, 1))
        p[10, :, 0] = False
        p[8, 0:2] = p[8, 0:2, ::-1].copy()
        self.truth = truth[self.layout]
        self.raw = {
            "scores": np.where(p[:, self.layout], 1, 0).astype(np.float32),
            "ns": np.ones((24, 8), np.int64),
        }
        self.primary = {"bestDirect": 22, "hits": (p == truth).sum((1, 2)).tolist()}
        self.reversed = (p[..., ::-1] == truth).sum((1, 2)).tolist()

    def panel(self):
        return st.panel(self.raw, self.truth, self.layout, self.primary, self.reversed)

    def test_grouping_and_reference(self):
        rows = self.panel()
        self.assertEqual(
            [r["paths"] for r in rows],
            [[8, 10], [8, 14], [8, 15], [8, 16], [8, 22], [14, 0], [22, 18]],
        )
        matched = rows[1]["byCount"]
        self.assertEqual(matched[0]["gap"], [-4, -4])
        self.assertEqual(matched[-1]["gap"], [4, 4])
        self.assertEqual(matched[1]["wins"], 1)
        self.assertEqual(matched[1]["joint"], 1)
        self.assertEqual(matched[4]["wins"], 35)
        self.assertEqual(matched[4]["masks"], 70)
        self.primary["bestDirect"] = 17
        self.assertEqual(self.panel()[5]["paths"], [8, 17])

    def test_guard_layout_and_reference(self):
        self.reversed[2] += 1
        with self.assertRaises(ValueError):
            self.panel()
        self.reversed[2] -= 1
        self.layout[0, 0] = self.layout[1, 2]
        with self.assertRaises(ValueError):
            self.panel()

    def test_replay_must_follow_primary(self):
        detail = {"seal": "mock", "crossing": {"reversedHits": self.reversed}}
        docs = {
            "scores": self.primary,
            "check": {**self.primary, "seal": "mock", "reproduced": True},
            "detail": detail,
        }
        for name, item in docs.items():
            (self.folder / (name + ".json")).write_text(json.dumps(item))
        replay = Mock(return_value=detail)
        modules = {
            "rtm_repair_memodaydory_isolate_score": SimpleNamespace(report=replay),
            "rtm_repair_memodaydory_isolate_prepare": SimpleNamespace(TEST=None),
            "rtm_repair_memodaydory_mistake_prepare": SimpleNamespace(
                design=lambda _: (None, self.layout),
                targets=lambda _: (self.truth, None, None),
            ),
        }
        with (
            patch.dict(sys.modules, modules),
            patch.object(st.io, "load", return_value=self.raw) as read,
        ):
            with self.assertRaises(ValueError):
                st.physical(self.folder, "wrong")
            replay.assert_not_called()
            self.assertTrue(st.physical(self.folder, "mock")["verified"])
            replay.return_value = {}
            with self.assertRaises(ValueError):
                st.physical(self.folder, "mock")
            (self.folder / "detail.json").unlink()
            with self.assertRaises(FileNotFoundError):
                st.physical(self.folder, "mock")
            read.assert_called_once()

    def test_reordered_grid_refused_before_join(self):
        (self.folder / "stale.json").write_text(json.dumps(st.META))
        arr = np.zeros((65536, 2, 2, 2, 2), bool)
        with (
            patch.object(st.io, "load", return_value={"predictions": arr}),
            patch.object(st, "summarize") as score,
        ):
            with self.assertRaisesRegex(ValueError, "reordered"):
                st.grid(self.folder, "mock")
            score.assert_not_called()

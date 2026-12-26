"""Check disjoint allocation and fail-closed publication with synthetic data."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import rtm_trust_unique_trial as trial


class UniqueTrial(unittest.TestCase):
    def test_disjoint(self):
        for v in trial.fresh.VERSIONS:
            for run in (795, 796):
                users = None
                for split in trial.provider.SPLITS:
                    rows = trial.panel.layout(v, run, split)
                    current = [g for g, _, _ in rows]
                    if users is not None:
                        self.assertEqual(current, users)
                    users = current
                    self.assertEqual(len(users), 4)
                    donors = [j for g, origins, _ in rows for j in origins if j != g]
                    self.assertEqual(sorted(users + donors), list(range(8)))
                    self.assertEqual(
                        len({tuple(g == j for j in origins) for g, origins, _ in rows}),
                        4,
                    )
                    self.assertEqual(sum(j for _, _, j in rows), 2)
                    self.assertEqual(sum(g == origins[j] for g, origins, j in rows), 2)

    def test_blocked(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(
                trial, "load", return_value=([{"version": 1381}], [{}], {}, "expected")
            ),
            patch.object(trial, "files", return_value=[]),
            patch.object(trial.verify, "publication", side_effect=ValueError) as pub,
            patch.object(trial, "target", return_value=Path(folder) / "absent"),
            patch.object(trial.subprocess, "check_output", return_value=folder),
            patch.object(trial.provider, "outcomes_for") as call,
        ):
            with self.assertRaises(AssertionError):
                trial.acquire("wrong")
            pub.assert_not_called()
            with self.assertRaises(ValueError):
                trial.acquire("expected")
            pub.side_effect = None
            pub.return_value = "a" * 40
            (Path(folder) / "rtm-unique-1381.started").touch()
            with self.assertRaises(FileExistsError):
                trial.acquire("expected")
            call.assert_not_called()

    def test_grade(self):
        y = np.ones((8, 16, 64))
        linked = np.tile([True, False], (8, 8))
        phase = np.zeros_like(y, dtype=int)
        phase[:, :8, :5] = np.arange(5)
        counts = trial.grade.draws()
        self.assertEqual(counts.shape, (50000, 8))
        diff = np.broadcast_to(np.tile(np.arange(4), 2)[:, None, None], y.shape)
        r = trial.grade.compare(diff, counts)
        self.assertEqual(r["bounds"], [1.5, 1.5])
        self.assertEqual(r["families"], [0, 1, 2, 3])
        self.assertEqual(r["leaveOut"][0], 2)
        arms = {
            k: 0 * y
            for k in ["force", "ignore", "withdrawn", "half", *map(str, range(28))]
        }
        arms["off"] = arms["posterior"] = y * 0.9
        arms["interaction"] = y.copy()

        def classify():
            return trial.grade.grade(y, linked, phase, arms, counts[:32])

        r = classify()
        self.assertTrue(r["pass"] and r["posteriorPass"])
        self.assertEqual(len(r["vs"]), 34)
        arms["interaction"][phase == 4] = 0.8
        r = classify()
        self.assertTrue(r["vs"]["off"]["gain"] > 0)
        self.assertFalse(r["guard"] or r["pass"])
        arms["withdrawn"] = y
        with self.assertRaises(AssertionError):
            classify()

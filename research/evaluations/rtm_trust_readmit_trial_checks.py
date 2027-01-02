"""Synthetic validation only. No live assignment or outcome calls."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_trust_readmit_trial as trial


class Trial(unittest.TestCase):
    def test_no_outcomes(self):
        with (
            patch.object(
                trial, "load", return_value=([{"version": 1347}], None, "expected")
            ),
            patch.object(trial.verify, "publication", side_effect=ValueError) as pub,
            patch.object(trial.provider, "outcomes_for") as call,
        ):
            with self.assertRaises(AssertionError):
                trial.acquire("wrong")
            pub.assert_not_called()
            with self.assertRaises(ValueError):
                trial.acquire("expected")
            call.assert_not_called()

    def test_no_duplicate(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with (
            TemporaryDirectory() as folder,
            patch.object(
                trial, "load", return_value=([{"version": 1347}], None, "expected")
            ),
            patch.object(trial.verify, "publication", return_value="a" * 40),
            patch.object(trial, "target", return_value=Path(folder) / "absent"),
            patch.object(trial.subprocess, "check_output", return_value=folder),
            patch.object(trial.provider, "outcomes_for") as call,
        ):
            (Path(folder) / "rtm-readmit-1347.started").touch()
            with self.assertRaises(FileExistsError):
                trial.acquire("expected")
            call.assert_not_called()

    def test_endpoints(self):
        flags = np.tile(np.arange(32) % 2 == 0, (4, 1))
        y = np.ones((4, 32, 64))
        pred = {
            k: np.zeros((32, 64))
            for k in (*trial.plan.run.MODES, *trial.plan.blind.policies(y))
        }
        pred["posterior"][:] = 0.9
        pred["positive"][:] = 1.0
        events = {k: [[] for _ in range(32)] for k in trial.plan.run.MODES}
        events["immediate"][0] = [[1, 62]]
        events["immediate"][1] = [[2, 63]]
        events["positive"][0] = [[1, 63]]
        inputs = [{"predictions": pred, "events": events}] * 4

        def classify():
            return trial.grade(
                y,
                0 * y,
                flags,
                inputs,
                np.ones((3, 128)) / 128,
                trial.fresh.VERSIONS[4:],
            )

        r = classify()
        self.assertTrue(r["pass"] and r["posteriorPass"])
        self.assertEqual(len(r["vs"]), 12)
        self.assertEqual(
            [a["cohort"] for a in r["firstResumptions"]],
            [1351, 1351, 1352, 1352, 1353, 1353, 1354, 1354],
        )
        self.assertEqual(r["firstResumptions"][0]["eight"]["n"], 2)
        events["positive"][0] = []
        r = classify()
        self.assertFalse(r["pass"])
        self.assertTrue(r["posteriorPass"])

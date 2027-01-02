"""Adversarial and degenerate one-check tests on small integer worlds."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_slope_policy as run


class TestPolicy(unittest.TestCase):
    def test_trigger_and_check_scope(self):
        x = np.ones((4, 8, 4, 2), np.int64)
        x[1, 3] = 16
        x[2, 6] = 16
        x[3] = 0
        truth = x.copy()
        truth[1, 3] *= -1
        total, lower, safe, ids = run.choose(x)
        self.assertTrue((ids[0] == -1).all())
        self.assertEqual(ids[1, 0], 3)
        self.assertEqual(ids[2, 0], 6)
        self.assertEqual(ids[3, 0], 0)
        self.assertTrue((lower[3] == 0).all())

        def read(j):
            data = run.observe(truth, j)
            self.assertEqual(data.shape, (3, 4, 2))
            return data

        vectors, amended = run.decide(x, total, safe, ids, read)
        np.testing.assert_array_equal(amended[:, 0], [False, True, False, False])
        np.testing.assert_array_equal(vectors[:, 5], truth.sum((1, 2)))
        raw = run.record(x, truth)
        run.verify(x, truth, raw)
        self.assertEqual(run.score(truth, total, raw)["trainingFailures"][5], 0)
        raw["vectors"][2, 5, 0] += 1
        with self.assertRaises(AssertionError):
            run.verify(x, truth, raw)

    def test_two_risks(self):
        x = np.zeros((1, 8, 4, 1), np.int64)
        x[0, :2] = 1
        raw = run.record(x, x)
        self.assertEqual(run.verify(x, x, raw)[0], 2)
        self.assertTrue((raw["vectors"][:, 5:] == 0).all())
        self.assertTrue((raw["vectors"][:, 2:5] != 0).all())
        truth = x.copy()
        truth[:, 0] = 0
        raw = run.record(x, truth)
        run.verify(x, truth, raw)
        self.assertTrue(raw["amended"][0, 0])
        self.assertEqual(raw["vectors"][0, 5, 0], 4)

    def test_one_error_guarantee(self):
        rng = np.random.default_rng(384375)
        x = rng.integers(-4, 5, (61, 8, 4, 7))
        for j in range(8):
            for code in range(17):
                truth = x.copy()
                signs = (
                    2 * ((code >> np.arange(4)) & 1) - 1
                    if code < 16
                    else np.zeros(4, np.int64)
                )
                truth[:, j] *= signs[:, None]
                raw = run.record(x, truth)
                failures = run.score(truth, x.sum((1, 2)), raw)["trainingFailures"]
                self.assertEqual(failures[5:], [0, 0, 0])

    def test_unsupported_correction(self):
        x = np.ones((3, 8, 4, 2), np.int64)
        x[:, 1] = 30
        with self.assertRaises(ValueError):
            run.record(x, x * 2)

    def test_archive(self):
        self.enterContext(patch.object(run, "SEEDS", (47712, 47713)))
        self.enterContext(patch.object(run, "N", 19))
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "tiny"
            with contextlib.redirect_stdout(io.StringIO()):
                run.collect(folder)
            seal = run.io.sha(folder / "guard.json")
            report = run.audit(folder, seal)
            json.dumps(report, allow_nan=False)
            self.assertTrue(report["guarantee"])
            self.assertTrue(report["exact"])
            with self.assertRaises(ValueError):
                run.audit(folder, "unknown")
            with self.assertRaises(FileExistsError):
                run.collect(folder)

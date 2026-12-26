"""Synthetic trial tests. No provider or trial artifact access."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_trust_joint_trial as t


class Trial(unittest.TestCase):
    def test_reject_wrong_key_and_unpublished(self):
        with (
            patch.object(
                t, "load", return_value=([{"version": 1324}], None, None, "expected")
            ),
            patch.object(t.verify, "publication", side_effect=ValueError) as publish,
            patch.object(t.provider, "outcomes_for") as acquire,
        ):
            with self.assertRaises(AssertionError):
                t.acquire("bad")
            publish.assert_not_called()
            with self.assertRaises(ValueError):
                t.acquire("expected")
            acquire.assert_not_called()

    def test_reject_repeated_call(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with (
            TemporaryDirectory() as path,
            patch.object(
                t, "load", return_value=([{"version": 1324}], None, None, "expected")
            ),
            patch.object(t.verify, "publication", return_value="a" * 40),
            patch.object(t, "target", return_value=Path(path) / "absent"),
            patch.object(t.subprocess, "check_output", return_value=path),
            patch.object(t.provider, "outcomes_for") as acquire,
        ):
            (Path(path) / "rtm-joint-1324.started").touch()
            with self.assertRaises(FileExistsError):
                t.acquire("expected")
            acquire.assert_not_called()

    def test_mismatch_veto(self):
        g = t.grade
        e = {
            "matched": ([True] * 8 + [False] * 8) * 2,
            "data": {"novel": [False, True] * 16},
        }
        y = np.ones((4, 32, 64))
        phase = np.zeros_like(y, int)
        phase[:, :16, 2:10] = 1
        phase[:, :16, 10:] = 3
        phase[:, 1:16:2, 2:10] = 2
        phase[:, 1:16:2, 10:] = 4
        z = np.zeros((*y.shape, 4, 2))
        z[..., 0, :] = 0.5
        extra = {
            k + "_" + j: z for k in g.sites.ARMS for j in ("eight", *g.sites.GATES)
        }
        x = extra[g.PRIMARY] = z.copy()
        x[..., 0, :] = [0.0, 1.0]
        fixed = {str(i): y * 0.5 for i in range(17)}

        def grade():
            return g.grade([e] * 4, fixed, extra, y, phase, np.ones((50, 64)))

        self.assertTrue(grade()["pass"])
        x[:, 8:16, :, 0, :] = [1.0, 0.0]
        report = grade()
        self.assertEqual(len(report["vs"]), 31)
        self.assertFalse(report["pass"])
        self.assertAlmostEqual(report["vsActive"]["mismatch"]["gain"], -0.25)

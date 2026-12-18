"""Check the size comparison with the original small model in both slots."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_transfer_size_trial as trial
import torch


class TransferChecks(unittest.TestCase):
    def test_small_model_replay(self):
        size = trial.size
        with (
            np.load(size.WEIGHTS) as small,
            np.load(trial.reference.fit.PATH) as fit,
            np.load(trial.model.source.PATH) as data,
        ):
            valid = data["test_slot"] != 0
            sample = {
                "teacher": fit["teacher"],
                "internal": small["scores"][0, valid],
                "relationOff": small["scores"][-1, valid],
                "divisor": small["divisors"][0],
                "checks": small["checks"],
                "ordinary": small["ordinary"],
                "revision": "test-small",
                "weights": size.LOCK,
                "source": trial.model.LOCK,
                "scale": 1.0,
            }
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(size, "REVISION", "test-small"),
        ):
            path = Path(directory) / "fixture.npz"
            threads = torch.get_num_threads()
            self.addCleanup(torch.set_num_threads, threads)
            torch.set_num_threads(1)
            with patch.object(trial.frozen, "PATH", path):
                np.savez(path, **sample)
                with self.assertRaises(AssertionError):
                    trial.forecasts("bad")
                p, *_ = trial.forecasts(trial.trial.sha(path))
                np.testing.assert_array_equal(p[0], p[4])
                np.testing.assert_allclose(p[2], p[3], atol=1e-10, rtol=0)
                result = trial.grade(p)
                self.assertFalse(result["pass"])
                old = trial.reference.fit.PATH.with_name(
                    "rtm-autoresearch-2031-reliability-collapse-trial.json"
                )
                prior = json.loads(old.read_text())["rows"]["distilled"]["panels"]
                for row, ref in zip(result["panels"], prior, strict=True):
                    self.assertEqual(row["gains"]["internal08"]["mean"], 0)
                    self.assertAlmostEqual(
                        row["substitution"]["gain"], ref["gain"], places=11
                    )
                sample["relationOff"][0] = 1.0
                np.savez(path, **sample)
                with self.assertRaises(AssertionError):
                    trial.forecasts(trial.trial.sha(path))

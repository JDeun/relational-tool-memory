"""Constrain the replication decision, signed domains and frozen reference path."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_trust_receipt_holdout_trial as trial

seal, score = trial.seal, trial.score


class HoldoutTests(unittest.TestCase):
    def test_manifest(self):
        files = seal.paths()
        self.assertTrue(all(p.is_file() for p in files if p.suffix == ".py"))
        self.assertIn("rtm_trust_receipt_holdout_trial.py", {p.name for p in files})
        for v in trial.panel.VERSIONS:
            self.assertNotIn(seal.target(v), files)
        seal.frozen.weights()

    def test_threshold(self):
        values = {
            k: {"0.01": {"vs": {"base_weight": {"bounds": [0.001, 0.01]}}}}
            for k in ("usual", "shifted")
        }
        self.assertTrue(trial.both(values, 0.01))
        values["shifted"]["0.01"]["vs"]["base_weight"]["bounds"][0] = 0.0
        self.assertFalse(trial.both(values, 0.01))

    def test_reference(self):
        with (
            np.load(score.tool.PATH, allow_pickle=False) as g,
            np.load(score.transfer.PATH, allow_pickle=False) as t,
        ):
            np.testing.assert_array_equal(seal.frozen.references(g["new"]), t["new"])

    def test_scored_steps(self):
        steps = np.tile(np.arange(0, 56, 8), (256, 1))
        y = np.zeros((256, 64))
        y[:, ::8] = 1
        valid = np.tile([True, False], 128)
        p = np.zeros((3, len(score.NAMES), 2, 256, 7))
        extra = np.zeros((3, len(score.transfer.NAMES), 2, 256, 7))
        with patch.object(
            score.source.grade.score, "draws", return_value=np.ones((5, 64))
        ):
            out = trial.summarize(y, steps, p, extra, valid)
        self.assertEqual(out["usual"]["0.1"]["rows"]["internal"]["brier"], 1.0)
        self.assertFalse(out["shifted"]["0.01"]["pass"])
        with self.assertRaises(AssertionError):
            trial.summarize(y, steps * 0, p, extra, valid)

    def test_domains(self):
        self.assertEqual(trial.panel.VERSIONS, tuple(range(1801, 1809)))
        for v in trial.panel.VERSIONS:
            with trial.fresh.active(v):
                trial.provider.select_fixture(795)
                for i in range(8):
                    self.assertEqual(
                        sum(
                            trial.provider.faulty_channel(s, i)
                            for s in trial.provider.SPLITS
                        ),
                        1,
                    )
                    for split in trial.provider.SPLITS:
                        a, b, _ = trial.provider.excursion(
                            trial.provider.domain(split), i
                        )
                        if v < 1805:
                            self.assertTrue(4 <= a <= 36 and 8 <= b - a <= 20)
                        else:
                            self.assertTrue(
                                (2 <= a <= 7 or 38 <= a <= 43) and 5 <= b - a <= 15
                            )

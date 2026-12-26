"""Check frozen weights, split separation and acceptance criteria on synthetic labels."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_timing_trial as trial


class TimingTransferChecks(unittest.TestCase):
    def test_namespaces(self):
        self.assertFalse(set(trial.fresh.VERSIONS) & set(trial.panel.VERSIONS))
        for v in trial.fresh.VERSIONS:
            with trial.fresh.active(v):
                trial.provider.select_fixture(795)
                for g in range(8):
                    assert (
                        sum(
                            trial.provider.faulty_channel(s, g)
                            for s in trial.provider.SPLITS
                        )
                        == 1
                    )
                    a, c, _ = trial.provider.excursion(
                        trial.provider.domain(trial.provider.SPLITS[0]), g
                    )
                    if v < 1120:
                        assert 4 <= a <= 36 and 8 <= c - a <= 20
                    else:
                        assert (2 <= a <= 7 or 38 <= a <= 43) and 5 <= c - a <= 15
                trial.provider.select_fixture(796)
                assert not any(
                    trial.provider.faulty_channel(s, g)
                    for s in trial.provider.SPLITS
                    for g in range(8)
                )

    def test_missing_records_block_requests(self):
        with (
            patch.object(trial.seal, "load", side_effect=ValueError),
            patch.object(trial.provider, "outcomes_for") as request,
        ):
            with self.assertRaises(ValueError):
                trial.acquire("bogus")
            request.assert_not_called()
        with (
            patch.object(trial.seal, "load", return_value=([], {}, "sealed")),
            patch.object(trial, "publication") as publish,
        ):
            with self.assertRaises(AssertionError):
                trial.acquire("bogus")
            publish.assert_not_called()

    def test_score(self):
        matched = np.arange(32) % 2 == 0
        y = np.zeros((4, 32, 64))
        phase = np.zeros_like(y)
        phase[:, :16, :10] = 1
        phase[:, :16, 10:20] = 2
        phase[:, :16, 20:30] = 3
        phase[:, :16, 30:] = 4

        direct = {"timing": np.full((32, 64), 0.6)} | {
            f"d{i}": np.full((32, 64), 0.7) for i in range(16)
        }
        old = {"age_legacy": np.full((32, 64), 0.8)} | {
            f"old{i}": np.full((32, 64), 0.9) for i in range(16)
        }
        items = [
            {
                "matched": matched,
                "predictions": old,
                "direct": direct,
                "data": {"novel": np.arange(32) % 4 == 0},
            }
        ] * 4
        internal = {
            k: np.full_like(y, 0.2 if k == "direction" else 0.5)
            for k in trial.score.MODES
        }
        counts = trial.score.draws()[:100]

        def test():
            return trial.score.evaluate(items, y, phase, {"m": internal}, counts)[
                "tests"
            ]["m"]

        row = test()
        self.assertTrue(row["pass"])
        self.assertEqual(len(row["vs"]), 37)
        self.assertAlmostEqual(row["vs"]["timing"]["gain"], 0.32)
        self.assertAlmostEqual(row["faultVsUnrestricted"]["gain"], 0.21)
        internal["direction"][:, ~matched] = 0.85
        self.assertFalse(test()["pass"])
        internal["direction"][:, ~matched] = 0.2
        internal["flat"][:] = 0.2
        self.assertFalse(test()["pass"])

    def test_replay_inputs(self):
        transfer = trial.seal.transfer
        rows = [{"x": [], "before": [], "version": v} for v in trial.fresh.VERSIONS]
        data = {"run": 1116, "sets": rows, "source": "test", "bridges": {}}
        with patch.object(
            transfer.write.projection, "digest", return_value=transfer.HELD
        ):
            self.assertEqual(transfer.verify(data), transfer.HELD)
            rows[0]["y"] = []
            with self.assertRaises(AssertionError):
                transfer.verify(data)
        self.assertEqual(set(transfer.FROZEN), set(trial.seal.MODELS))
        for m in trial.seal.MODELS:
            self.assertEqual(transfer.FROZEN[m], trial.seal.sha(trial.seal.raw(993, m)))

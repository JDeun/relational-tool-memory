"""Check eligibility, causal timing and independent evaluation on synthetic labels."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_age_audit_trial as trial


class ConfirmationTransferChecks(unittest.TestCase):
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
                    if v < 1089:
                        assert 4 <= a <= 36 and 8 <= c - a <= 20
                    else:
                        assert (2 <= a <= 7 or 38 <= a <= 43) and 5 <= c - a <= 15
                trial.provider.select_fixture(796)
                assert not any(
                    trial.provider.faulty_channel(s, g)
                    for s in trial.provider.SPLITS
                    for g in range(8)
                )

    def test_nonanticipation(self):
        rows = [(None, None, None, 1)] * 64
        ledger = dict.fromkeys(range(4, 64, 8), 1)
        choose = trial.seal.plan.choice

        def call():
            return choose(0, (None, None, rows, ledger, None))

        self.assertEqual(call()["index"], 3)
        ledger[12] = 0
        first = call()
        self.assertEqual(first["step"], 12)
        for j in list(ledger)[2:]:
            ledger[j] = 0
            self.assertEqual(call(), first)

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
        names = [
            "both",
            "weak",
            "sameOnly",
            "differentOnly",
            "newOnly",
            "replace",
            "reassess",
            "fixedTrust",
            "ignore",
        ] + [f"control{j}" for j in range(24)]
        p = {n: np.full((32, 64), 0.8) for n in names}
        p["both"][matched] = 0.5
        items = [
            {
                "matched": matched,
                "predictions": p,
                "data": {"novel": np.arange(32) % 4 == 0},
            }
        ] * 4
        test = np.full_like(y, 0.8)
        test[:, matched] = 0.1
        predictions = {
            "after": test,
            "before": np.full_like(y, 0.8),
            "disabled": np.broadcast_to(p["both"], y.shape),
        }
        counts = trial.score.previous.draws()[:100]
        result = trial.score.evaluate(items, y, phase, {"m": predictions}, counts)
        assert result["matched"] == result["ignored"] == 4096
        self.assertTrue(result["tests"]["both"]["pass"])
        self.assertTrue(result["tests"]["m"]["pass"])
        test[0, 1, 0] = 0.6
        with self.assertRaises(AssertionError):
            trial.score.evaluate(items, y, phase, {"m": predictions}, counts)

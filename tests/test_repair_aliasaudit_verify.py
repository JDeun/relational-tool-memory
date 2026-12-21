"""Check the integer inspection solver and replay with synthetic transitions."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_aliasaudit_verify as audit


class AgreementAuditVerify(unittest.TestCase):
    def test_short_horizons(self):
        for length in (1, 4, 9):
            result = audit.solve(length)
            with patch.object(audit.src, "N", length):
                posterior, error = audit.src.beliefs()
                value, buy, greedy = audit.src.plan(error)
            np.testing.assert_allclose(
                result["posterior"], posterior, rtol=0, atol=1e-14
            )
            np.testing.assert_allclose(result["error"], error, rtol=0, atol=1e-14)
            np.testing.assert_allclose(result["value"], value, rtol=0, atol=1e-14)
            np.testing.assert_array_equal(result["buy"], buy)
            np.testing.assert_array_equal(result["greedy"], greedy)
            np.testing.assert_array_equal(result["greedy"][-1], result["buy"][-1])
        self.assertAlmostEqual(audit.solve(1)["value"][0, 0, 0], 0.08)
        self.assertEqual(result["posterior"][0, 0], 0.5)
        self.assertAlmostEqual(result["posterior"][1, 0], 285 / (285 + 401))

    def test_fresh_counts(self):
        # Probe all at step 0, then inspect again only after a mismatch.
        buy = np.zeros((64, 65, 65), bool)
        buy[0, 0, 0] = buy[1, 1, 1] = buy[48, 0, 0] = True
        greedy = np.zeros_like(buy)
        env = np.full((1, 64), 17)
        env[:, 1] = 44
        result = audit.replay(buy, greedy, env)
        calls, miss = result["calls"][0], result["miss"][0]
        bad = 0.01 + 0.8 * 0.17
        self.assertEqual(calls[0, 0], 1.0)
        self.assertAlmostEqual(calls[0, 1], 0.18 + 0.82 * bad)
        self.assertAlmostEqual(miss[0, 1], (1 - bad) * (0.01 + 0.8 * 0.44))
        np.testing.assert_allclose(calls[[1, 3]], 0.18)
        np.testing.assert_array_equal(calls[2], 1.0)
        np.testing.assert_array_equal(miss[2], 0.0)
        np.testing.assert_allclose(miss[3], 0.01 + 0.008 * env[0])
        np.testing.assert_array_equal(calls[4, ::16], 1.0)
        np.testing.assert_allclose(calls[4, 1::16], 0.18)
        np.testing.assert_allclose(result["risk"][0], miss + 0.08 * calls)

    def test_rates_with_ties(self):
        rng = np.random.default_rng(712)
        choice = rng.integers(-1, 2, (2, 7, 2, 64))
        side = rng.integers(0, 2, 64)
        miss = rng.random((3, 5, 64))
        got = audit.rates(choice, side, miss)
        expected = np.zeros_like(got)
        for d, m in np.ndindex(2, 2):
            answer = (1 - 2 * side) * (1 - 2 * d)
            prediction = choice[:, :, m]
            hit = np.where(prediction == 0, 0.5, prediction == answer)
            weight = (miss if d != m else 1 - miss).mean(-1) / 2
            expected += weight[..., None, None, None] * hit
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-14)
        with self.assertRaises(ValueError):
            audit.rates(choice + 1, side, miss)

    def test_full_size_decision_table(self):
        result = audit.solve()
        # Distinct synthetic changes. No model outputs are involved.
        env = np.broadcast_to(np.arange(9, 17)[:, None], (8, 64))
        outcomes = audit.replay(result["buy"], result["greedy"], env)
        self.assertEqual(outcomes["risk"].shape, (8, 5, 64))
        np.testing.assert_array_equal(outcomes["calls"][:, 0, 0], 1)
        np.testing.assert_allclose(
            outcomes["risk"][:, 4, :16], outcomes["risk"][:, 4, 48:]
        )
        self.assertTrue((result["buy"] & ~result["greedy"]).any())

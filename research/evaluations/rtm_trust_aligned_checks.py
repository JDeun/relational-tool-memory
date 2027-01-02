"""No write is allowed before its designated checkpoint."""

import unittest

import numpy as np
import rtm_trust_aligned_paths as trial

test = trial.test


class AdaptiveChecks(unittest.TestCase):
    def test_future_decisions(self):
        rng = np.random.default_rng(1213)
        f, p = rng.dirichlet(np.ones(5), 2)
        rows = []
        for i in range(64):
            v = rng.uniform(0.02, 0.1, (5, 4))
            obs = v.copy()
            if i % 2 == 0:
                obs[:, :2] = 0
            rows.append((obs, v, 1, None if i % 2 else 1))
        args = f, p, rows, 0.05
        h = rng.uniform(0.01, 0.15, (2, 64))
        prices = {
            "active": np.full((32, 9), 0.0001),
            "contrast": np.full((32, 9), 0.01),
        }
        replies = rng.integers(2, size=64).tolist()
        for metric, cut in trial.data.ORDER[2:]:
            ledger, ref, _ = test.policy.trace(
                *args, h, set(), replies.__getitem__, metric, prices
            )
            calls = []

            def ask(t, log=calls):
                log.append(t)
                return replies[t]

            result = test.evaluate(
                args,
                h,
                prices,
                ledger,
                ask,
                {"joint": ref},
                {"neutral": 0.0, "changed": 0.1},
                cut=cut,
                metric=metric,
            )
            self.assertTrue(all(t >= cut for t in calls))
            self.assertEqual(result["A"]["steps"], list(ledger))
            self.assertEqual(result["A"]["state"], test.digest(ref[cut:].tolist()))
            for k in ("B", "C", "D"):
                self.assertEqual(result["neutral"][k]["steps"], list(ledger))
                np.testing.assert_allclose(
                    result["neutral"][k]["p"], result["A"]["p"], rtol=0, atol=1e-12
                )
                self.assertEqual(
                    [t for t in result["changed"][k]["steps"] if t < cut],
                    [t for t in ledger if t < cut],
                )

    def test_survival(self):
        h = np.full((2, 64), 0.02)
        for cut in (1, 16, 32, 48, 63):
            v = test.tilt(h, 0.125, cut)
            np.testing.assert_array_equal(v[:, cut - 1 :], h[:, cut - 1 :])
            prior = np.prod(1 - h[0, : cut - 1])
            post = np.prod(1 - v[0, : cut - 1])
            self.assertAlmostEqual(1 / post - 1, np.exp(2) * (1 / prior - 1), places=11)

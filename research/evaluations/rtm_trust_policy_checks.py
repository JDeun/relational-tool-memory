"""R1206. Match prospective and realized updates and verify equal read budgets."""

import unittest

import numpy as np
import rtm_trust_policy as policy


class PolicyChecks(unittest.TestCase):
    def test_gains(self):
        rng = np.random.default_rng(120601)
        for _ in range(20):
            x = rng.dirichlet(np.ones(16)).reshape(4, 2, 2)
            result = policy.scores(x)
            self.assertGreaterEqual(result["uncertain"], 0)
            self.assertLessEqual(result["uncertain"], result["contrast"] + 1e-12)
            p = x.sum((0, 2))
            v = x.sum(1)
            for k, f in (
                ("active", lambda a: a[1:3].sum()),
                ("value", lambda a: a[:, 1].sum()),
                ("cause", lambda a: a.sum(1)),
            ):
                q = sum(
                    p[i] * np.square(f(x[:, i] / p[i]) - f(v)).sum() for i in (0, 1)
                )
                self.assertAlmostEqual(result[k], q)

    def test_budget_and_timing(self):
        rng = np.random.default_rng(120602)
        first, prior = rng.dirichlet(np.ones(5), 2)
        h = np.full((2, 64), 0.05)
        rows = []
        for i in range(64):
            vals = rng.uniform(0.02, 0.1, (5, 4))
            obs = vals.copy()
            if i % 2 == 0:
                obs[:, :2] = 0
            rows.append((obs, vals, 1, None if i % 2 else 1))
        prices = {k: np.full((32, 9), 0.001) for k in policy.SCORES}
        for name in policy.POLICIES:

            def run(last, mode=name):
                def read(step):
                    self.assertEqual(step % 2, 0)
                    return int(step >= last)

                return policy.trace(
                    first,
                    prior,
                    rows,
                    0.05,
                    h,
                    set(range(0, 64, 8)),
                    read,
                    mode,
                    prices,
                )

            a, x, _ = run(64)
            c, y, _ = run(24)
            self.assertEqual(len(a), 32 if name == "all" else 8)
            self.assertEqual(len(a), len(c))
            self.assertEqual([t for t in a if t <= 24], [t for t in c if t <= 24])
            np.testing.assert_array_equal(x[:24], y[:24])
            if name == "spacing":
                self.assertEqual(list(a), list(range(2, 64, 8)))

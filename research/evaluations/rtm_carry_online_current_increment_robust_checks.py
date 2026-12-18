"""R3132. Verify regularized objective and certificates from both sets of constraints."""

import json
import unittest

import numpy as np
import rtm_carry_online_current_increment_bounds_checks as exact
import rtm_carry_online_current_increment_robust_score as test


class TestRobust(unittest.TestCase):
    def test_regularization(self):
        rng = np.random.default_rng(3129)
        a = rng.normal(size=(8, 12))
        q = rng.uniform(size=(8, 12))
        c = rng.normal(size=8)
        v = rng.uniform(size=12)
        u, w, t = test.fit.regularized(a, q, c, 0.25)
        np.testing.assert_allclose(
            u @ v - w @ (v * v) - t,
            a @ v - q @ (v * v) - c - 0.25 * ((1 - v) ** 2).sum(),
            rtol=0,
            atol=1e-12,
        )

    def test_known_optimum(self):
        a = np.array([[0.0], [2.0]])
        q = np.ones_like(a)
        c = np.array([0.0, 1.0])
        x, _, lo, hi, _ = test.fit.fit(a, q, c)
        self.assertAlmostEqual(x[0], 0.5, places=6)
        self.assertAlmostEqual(lo, -0.25 * (1 + test.fit.PENALTY), places=8)
        self.assertLess(hi - lo, 1e-9)

    def test_certificates(self):
        folder = test.TABLE.parent
        doc = json.loads(test.TABLE.read_text())
        report = json.loads(
            (folder / "rtm-autoresearch-3132-robust-score.json").read_text()
        )
        for level, size in test.train.LEVELS.items():
            r = doc["tables"][level]
            a, q, c = test.extract(r, size)
            x, y, z = test.fit.regularized(a, q, c, doc["penalty"])
            exact.check(
                {**r, "linear": x.tolist(), "penalty": y.tolist(), "target": z.tolist()}
            )
            n = 3110 if level == "support" else 3116
            suffix = "3110-bounds" if n == 3110 else "3116-strength"
            held = json.loads((folder / f"rtm-autoresearch-{suffix}.json").read_text())
            prior = held["results"][level]["noExtra"]
            if n == 3116:
                aa, qq, cc = test.extract(prior, size)
            else:
                aa, qq, cc = [
                    np.array(prior[k]) for k in ("linear", "penalty", "target")
                ]
            idx = [held["keys"].index(k) for k in doc["keys"]]
            row = report["jointOracle"][level]
            status = exact.check(
                {
                    **row,
                    "linear": a.tolist() + aa[idx].tolist(),
                    "penalty": q.tolist() + qq[idx].tolist(),
                    "target": c.tolist() + cc[idx].tolist(),
                }
            )
            self.assertEqual(status, row["status"])


if __name__ == "__main__":
    unittest.main()

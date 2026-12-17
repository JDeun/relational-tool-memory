"""Check the prefix tilt against enumerated start times and a neutral write."""

import unittest

import numpy as np
import rtm_trust_prefix as run


class PrefixTests(unittest.TestCase):
    def test_hazard_tilt(self):
        rng = np.random.default_rng(1210)

        def mass(h):
            survive = np.r_[1.0, np.cumprod(1 - h[0])]
            return np.r_[h[0] * survive[:-1], survive[-1]]

        for _ in range(24):
            h = rng.uniform(0, 0.1, (2, 64))
            np.testing.assert_array_equal(h, run.tilt(h, 0.0))
            for s in (-1.0, -0.05, 0.1, 1.0):
                expected = mass(h)
                expected[:31] *= np.exp(16 * s)
                new = run.tilt(h, s)
                np.testing.assert_array_equal(new[:, 31:], h[:, 31:])
                np.testing.assert_array_equal(new[1], h[1])
                np.testing.assert_allclose(
                    mass(new), expected / expected.sum(), atol=1e-13, rtol=0
                )

    def test_equal_evidence(self):
        rng = np.random.default_rng(12101)
        f, p = rng.dirichlet(np.ones(7), 2)
        h = np.full((2, 64), 0.05)
        rows = []
        for i in range(64):
            v = rng.uniform(0.02, 0.1, (7, 4))
            obs = v.copy()
            if i % 2 == 0:
                obs[:, :2] = 0
            rows.append((obs, v, 1, None if i % 2 else 1))
        schedule = dict.fromkeys(range(0, 64, 8), 1)
        ref = run.policy.age.filter_age(f, p, rows, schedule, 0.05, h[None])[0]

        def read(t):
            self.assertGreaterEqual(t, run.CUT)
            return t % 3 == 0

        outputs = run.evaluate(
            (f, p, rows, 0.05),
            h,
            {"contrast": np.full((32, 9), 0.1)},
            schedule,
            read,
            {"joint": ref},
            {"off": 0.0, "tilt": 0.15},
        )
        a = outputs["A"]
        for paths in outputs.values():
            if paths is a:
                continue
            for row in paths.values():
                self.assertEqual(len(row["steps"]), 8)
                self.assertEqual(row["steps"][:4], [0, 8, 16, 24])
        for row in outputs["off"].values():
            self.assertEqual(row["steps"], a["steps"])
            for k in ("p", "r"):
                np.testing.assert_allclose(row[k], a[k], rtol=0, atol=1e-12)

"""R1149. Blind single-choice decisions and exact recovery of the selected record."""

import unittest

import numpy as np
import rtm_age_history_audit as test


class Audit(unittest.TestCase):
    def test_blind(self):
        rng = np.random.default_rng(1149)
        z = np.exp(rng.normal(0, 4, size=32))
        x = test.evidence(z)
        damaged = test.hypotheses(x[:16])
        out = test.choose(test.PRIOR, damaged)
        for i, obs in enumerate(damaged):
            single = test.choose(test.PRIOR, obs)
            p = single["prob"]
            m = single["next"]
            mu = p @ m
            for k, v in single["choices"].items():
                np.testing.assert_allclose(v, out["choices"][k][i], rtol=0, atol=1e-12)
                self.assertAlmostEqual(v.sum(), 1.0)
            for j in range(16):
                rest = (mu - p[j] * m[j]) / (1 - p[j])
                gain = p[j] * (m[j] - mu) ** 2 + (1 - p[j]) * (rest - mu) ** 2
                self.assertAlmostEqual(gain, single["variance"][j], places=12)
            clean = test.hypotheses(obs)[i]
            np.testing.assert_array_equal(clean, x[:16])
            recovered = test.replay(test.PRIOR, np.vstack([clean, x[16:]]))[2]
            np.testing.assert_allclose(
                recovered, test.study.rates(z, 1 / 16), rtol=0, atol=1e-12
            )

    def test_no_evidence(self):
        x = test.evidence(np.ones(16))
        result = test.choose(test.PRIOR, x)
        np.testing.assert_allclose(result["next"], 0.5, rtol=0, atol=1e-12)
        for k, p in result["choices"].items():
            if k != "recent":
                np.testing.assert_array_equal(p, np.full(16, 1 / 16))

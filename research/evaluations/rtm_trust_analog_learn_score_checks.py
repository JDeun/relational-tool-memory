"""R1834. Cross-check the vectorized Brier loss with the R1825 scalar path."""

import unittest

import numpy as np
import rtm_trust_analog_learn_score as trial
import rtm_trust_analog_write_checks as source
import torch


class LearnedLoss(unittest.TestCase):
    def test_all_arms(self):
        d = source.Analog()
        d.setUp()
        rng = np.random.default_rng(183401)
        s = rng.normal(size=(6, 2, 8, 14))
        y = d.y.reshape(2, 7)
        for i, e in enumerate(trial.mem.proj.RATES):
            values = trial.risks(s, d.pair, y, e)
            for j, k in enumerate(trial.learn.ARMS):
                for m, mode in enumerate(("before", "after")):
                    for state in (0, 3, 7):
                        p = trial.learn.exp.forecast(
                            d.pair, torch.from_numpy(s[j, m, state])
                        )[i]
                        cost = trial.grade.source.loss(p, y, e)
                        ref = values[f"new_{k}_{mode}"][state].reshape(2, 7).mean(-1)
                        np.testing.assert_allclose(cost, ref, atol=1e-12, rtol=0)

    def test_mixture(self):
        rng = np.random.default_rng(183402)
        data = rng.random((8, 1792))
        mean = trial.score.aggregate(data, 0.5)
        clean = trial.score.aggregate(data, 1.0)
        corrupt = trial.score.aggregate(data, 0.0)
        np.testing.assert_allclose(clean, data[0].reshape(-1, 7).mean(1))
        np.testing.assert_allclose(mean, (clean + corrupt) * 0.5, rtol=0, atol=1e-14)

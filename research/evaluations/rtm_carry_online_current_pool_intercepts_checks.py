"""R2720. Isolate the intercept manipulation and path weights."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_intercepts_score as run
import torch

fit = run.fit


class Intercepts(unittest.TestCase):
    def test_only_intercepts(self):
        for k in fit.FIT:
            w, t = fit.initial(k)
            for label, value in (("neutral", 0.0), ("reversed", -1.0)):
                a, u = fit.start(k, label)
                torch.testing.assert_close(w, a, rtol=0, atol=0)
                torch.testing.assert_close(
                    t[:, 0, 0] * value, u[:, 0, 0], rtol=0, atol=0
                )
                u[:, 0, 0] = t[:, 0, 0]
                torch.testing.assert_close(u, t, rtol=0, atol=0)
            self.assertEqual(t[0, 0, 0].item(), 2.2)

    def test_weighted_stats(self):
        x = np.zeros((1, 9, 3, 3))
        x[0, 0, :, 2] = 1
        x[0, 1, :, 1] = 1
        sel = np.ones(x.shape[:-1], bool)
        v = run.stats(x, sel)
        self.assertEqual(v["mass"], 3.0)
        self.assertEqual(v["greater"], 0.5)
        self.assertEqual(v["strength"], [0, 0.0625, 0.5])
        self.assertIsNone(run.stats(x, ~sel)["greater"])

    def test_conditions(self):
        self.assertEqual(len(fit.INIT) * 2 * len(run.MAIN) * len(run.score.TARGET), 48)
        self.assertEqual(
            set(run.MAIN),
            {"direct", "constant", "relationOff", "aligned", "sameOnly", "full"},
        )


if __name__ == "__main__":
    unittest.main()

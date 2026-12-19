"""Check single-receipt decisions against explicit Bayesian conditioning."""

import unittest

import numpy as np
import rtm_carry_delivery_review as study

run = study.run


class Review(unittest.TestCase):
    def test_full_sum(self):
        rng = np.random.default_rng(1907)
        steps = np.arange(4, 64, 8)
        count = (2 ** np.searchsorted(steps, np.arange(64), side="right")).sum()
        x = np.stack((rng.normal(size=count), rng.random(count)))
        main = run.integrate(x, steps[None], run.priors())[-1]
        table, z, locations = study.condition(x, steps[None], main)
        log, p = study.tree.expand(x, steps)
        for m in [30, 154]:
            idx = run.indices(steps, 0, m)[0]
            t = steps[3]
            self.assertEqual(idx[t], locations[0, m % 16])
            np.testing.assert_array_equal(
                table[:, :, idx[:t]], np.broadcast_to(main[idx[:t]], (4, 2, t))
            )
            evidence = np.exp(log[m ^ run.IDS]) * run.priors()[-1, :, None]
            for j in range(4):
                w = evidence * run.MASKS[:, j, None]
                self.assertAlmostEqual(
                    z[j, 0, m % 16], w[:, t].sum() / evidence[:, t].sum()
                )
                for flag, v in enumerate([evidence - w, w]):
                    ref = (v * p[m ^ run.IDS]).sum(0) / v.sum(0)
                    np.testing.assert_allclose(
                        ref[t:], table[j, flag, idx[t:]], atol=1e-12, rtol=0
                    )

    def test_information_is_not_flip_probability(self):
        z = np.array([0.5, 0.1, 0.2, 0.8])[:, None]
        p = np.zeros((4, 2, 1))
        p[1, 1] = 1
        picks, benefit = study.decide(z, p)
        self.assertEqual(picks[:, 0].tolist(), [1, 3, 0, 0, 1, 2, 3])
        before = (1 - z) * p[:, 0] + z * p[:, 1]
        err = before * (1 - before)
        after = (1 - z) * p[:, 0] * (1 - p[:, 0]) + z * p[:, 1] * (1 - p[:, 1])
        np.testing.assert_allclose(err - after, benefit)
        picks, _ = study.decide(z * 0, p)
        self.assertEqual(picks[0, 0], 0)

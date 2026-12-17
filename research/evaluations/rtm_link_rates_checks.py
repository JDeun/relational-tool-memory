"""Check conditional cubic interpolation and interior decision boundaries."""

import unittest

import numpy as np
import rtm_link_rates_score as trial

s = trial.study


class RateTests(unittest.TestCase):
    def test_real(self):
        rng = np.random.default_rng(1188)
        groups = []
        for _ in range(4):
            u, v = rng.random((2, 16))
            z = rng.normal(size=16)
            obs = np.vstack([z, z[s.a.swap.INDEX]])
            groups.append(s.a.scores(obs, u, v, 0.4, {}, True))
        outputs, _, checks = s.conditional(groups)
        values = checks["no_bit"][0]
        pred = np.stack([p for p, _ in groups])
        raw = s.t.old.moments(pred)
        act = np.stack([x["no_bit"][1] for _, x in groups])
        hit = (act[:, 1:] * s.a.swap.MASK).sum(2)
        for r in (0.001, 0.15, 0.39, 0.91, 0.999):
            prob = s.a.lottery(values, np.r_[1 - r, np.full(120, r / 120)])
            actual = (
                (raw[:, :, :1] - raw[:, :, 1:]) * (hit * prob[:, 1:])[..., None]
            ).mean(2)
            np.testing.assert_allclose(
                trial.poly.polyval(r, outputs["no_bit"][1:]), actual, rtol=0, atol=1e-13
            )

    def test_turn(self):
        bounds = trial.limits([1.0, -4.0, 4.0])
        self.assertEqual(bounds["minRate"], 0.5)
        self.assertEqual(bounds["max"], 1.0)
        values = np.tile([1.0 + 1e-12, -4.0, 4.0, 0.0], (32, 1))
        stat = trial.wins(values)
        self.assertEqual(stat["min"], 0)
        self.assertEqual(stat["max"], 32)

import unittest

import numpy as np
import rtm_carry_online_budget_agreement_blend as run


class TestAgreementTransfer(unittest.TestCase):
    def test_all_cells(self):
        x = np.zeros((24, 43))
        i = np.arange(24)
        x[i, 1 + i // 8] = 1
        x[:, 5] = (i // 4) % 2
        x[:, 7] = 0.5 + 0.1 * ((i // 2) % 2)
        x[:, 8] = 0.4
        x[:, 10] = i % 2
        np.testing.assert_array_equal(run.evidence(x, np.full(24, 0.7)), i)
        x[0, 1] = 0
        with self.assertRaises(ValueError):
            run.evidence(x, np.full(24, 0.7))

    def test_weighted_loss(self):
        rng = np.random.default_rng(10)
        keys = rng.integers(0, 22, 200)
        f, d, y, w = rng.random((4, 200))
        stats = run.moments(keys, d, f, y, w)
        rule = run.AgreementTransfer(stats)
        self.assertAlmostEqual(float(rule.rates[-1]), float(rule.pooled))
        for j, t in enumerate(rule.rates.numpy()):
            where = keys == j
            ts = np.r_[t, np.linspace(0, 1, 1001)]
            obj = (
                (f[where] + ts[:, None] * (d - f)[where] - y[where]) ** 2 * w[where]
            ).sum(1)
            obj += stats[0].sum() / 24 * (ts - float(rule.pooled)) ** 2
            self.assertLessEqual(obj[0], obj.min() + 1e-14)
        self.assertFalse(run.AgreementTransfer(stats * 0).rates.any())

    def test_unchanged_controls_and_prefix(self):
        p = np.random.default_rng(9).random((2, 9, 1, 1, 5))
        p[:, 7] = 0.5
        x = np.zeros((3, 43))
        x[:, 1] = 1
        obs = (
            np.where(np.arange(5).reshape(1, 1, 5) >= 2),
            None,
            None,
            x,
            None,
            np.full(3, 0.5),
        )
        rule = run.Transform(run.AgreementTransfer(np.zeros((2, 24))))
        z = rule(obs, p)
        np.testing.assert_array_equal(p[..., :2], z[..., :2])
        np.testing.assert_array_equal(p[:, 5:8], z[:, 5:8])
        np.testing.assert_array_equal(z[:, run.MIX, ..., 2:], 0.5)
        alt = p.copy()
        alt[..., 4] = 0.5
        np.testing.assert_array_equal(rule(obs, alt)[..., :4], z[..., :4])

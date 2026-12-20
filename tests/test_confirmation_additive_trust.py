import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_additive_trust as m


class AdditiveTrust(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5599)
        self.direct = rng.dirichlet(np.ones(6), (4, m.s.D))
        self.x = rng.random((3, 36, 6))
        self.key = np.arange(8) % 4
        self.ids = np.arange(36) % 8
        self.y = rng.random(36)
        self.w = rng.random((3, 36))
        phi = np.zeros((3, 8, m.s.D))
        phi[..., :2] = 0.25
        phi[..., 13:16] = 0.5 * rng.dirichlet(np.ones(3), (3, 8))
        self.designs = [phi] * m.M
        self.rng = rng

    def test_centered_training_matches_direct_loss(self):
        stats = (
            m.base.conditional.storage(2 * m.M, 4),
            np.zeros((4, 2 * m.M, 4)),
            np.zeros((4, 4, m.M, m.K)),
        )
        m.train(
            stats,
            self.direct,
            0,
            self.designs,
            self.key,
            self.ids,
            self.x,
            self.y,
            self.w,
        )
        pi, d = m.direct(self.designs, self.key, self.direct)
        p0 = np.einsum("rnk,rnk->rn", self.x, pi[:, self.ids])
        for n in (0, m.M):
            feat = m.features(self.designs)[n]
            k = feat.shape[-1]
            for r in range(4):
                c = self.direct[r, 0]
                take = self.key[self.ids] == r
                i = self.ids[take]
                z = m.add.apply(pi[:, i], d[:, i], c, feat[:, i], m.s.CHECK[:k])
                pred = np.einsum("rnk,rnk->rn", self.x[:, take], z)
                diff = self.w[:, take] * (
                    (pred - self.y[take]) ** 2 - (p0[:, take] - self.y[take]) ** 2
                )
                loss = stats[1][0, n, r]
                self.assertAlmostEqual(loss, diff.sum(), places=12)
                coef, info = m.fit_cell(*stats[0][0][n][r], loss, c, k)
                self.assertLess(info["gap"], 1e-6)
                np.testing.assert_array_equal(
                    coef[3:], np.broadcast_to(c, coef[3:].shape)
                )

    def test_empty_training_and_recovery(self):
        study = m.study_type(None, np.stack([self.direct] * 4))
        params = m.fit(study.storage(None), np.stack([self.direct] * 4), [])
        out = m.decisions(
            self.designs, self.key, self.direct, params["z"][0], params["mean"][0]
        )
        np.testing.assert_array_equal(out, np.broadcast_to(out[-1], out.shape))

    def test_same_direction_matches_mass(self):
        mean = self.rng.dirichlet(np.ones(6), (4, m.M))
        z = np.broadcast_to(
            np.tile(mean, (1, 2, 1))[:, :, None, :], (4, 2 * m.M, m.K, 6)
        )
        out = m.decisions(self.designs, self.key, self.direct, z, mean)
        for start in (m.M, 2 * m.M):
            np.testing.assert_allclose(
                out[: m.M], out[start : start + m.M], atol=1e-15, rtol=0
            )

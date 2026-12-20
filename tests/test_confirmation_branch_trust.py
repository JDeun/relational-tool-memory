import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_branch_trust as m


class BranchTrust(unittest.TestCase):
    def test_route_stays_at_write(self):
        raw = np.zeros((3, 3, 55))
        raw[:, 2, 5] = 1
        raw[:, 2, 16] = 1
        cur = np.array([0, 0, 1, 2, 2])
        bit = cur == 2
        args = (cur, bit, [0, 2], [0, 0, 1])
        np.testing.assert_array_equal(m.route(raw, bit, *args), [0, 0, 3])
        with self.assertRaises(AssertionError):
            m.route(raw, [1, 0, 0, 1, 1], *args)
        raw[2, 2, 16] = 0
        with self.assertRaises(AssertionError):
            m.route(raw, bit, *args)

    def test_first_decision_keeps_branch_and_features(self):
        phi = np.zeros((3, 2, m.s.D))
        phi[:, 0, 0] = 1
        phi[:, 1, 1] = 1
        beta = np.zeros((4, len(m.s.VIEWS), m.s.D, 6))
        beta[0, ..., 0] = 1
        beta[0, :, 1, :] = np.eye(6)[1]
        beta[1:, ..., 2] = 1
        z, w = m.decisions(
            [phi] * len(m.s.VIEWS), np.array([0, 3]), beta, [0, 1, 1], [0, 0, 0]
        )
        self.assertEqual(w.shape, (10, 3, 3, 6))
        np.testing.assert_array_equal(w[-1, ..., 0], 1)
        np.testing.assert_array_equal(w[0, :, 1:, 2], 1)
        np.testing.assert_array_equal(z[0], z[-1])

    def test_empty_cell_uses_anchor(self):
        out, stats = m.fit_cell(*m.conditional.storage(1, 1)[0][0][0], 0)
        np.testing.assert_array_equal(out[:, 0], 1)
        self.assertEqual(stats["gap"], 0)
        self.assertEqual(stats["active"], 0)

    def test_partition_preserves_request_loss(self):
        rng = np.random.default_rng(5598)
        x = rng.random((3, 36, 6))
        ids = np.arange(36) % 8
        phi = np.zeros((3, 8, m.s.D))
        phi[..., :3] = rng.dirichlet(np.ones(3), (3, 8))
        stats = m.conditional.storage(1, 4), np.zeros((4, 1, 4))
        y = rng.random(36)
        w = rng.random((3, 36))
        m.train(stats, 0, [phi], np.arange(8) % 4, ids, x, y, w)
        p = np.einsum("rnk,rnk->rn", x, (phi @ m.s.CHECK)[:, ids])
        for i in range(4):
            take = ids % 4 == i
            diff = w * ((p - y) ** 2 - (x[..., 0] - y) ** 2)
            self.assertAlmostEqual(stats[1][0, 0, i], diff[:, take].sum(), places=12)
            _, info = m.fit_cell(*stats[0][0][0][i], stats[1][0, 0, i])
            self.assertLess(info["gap"], 1e-6)

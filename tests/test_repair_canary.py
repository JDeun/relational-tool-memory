import unittest

import numpy as np
import rtm_repair_canary_data as src
import rtm_repair_canary_layer as layer
import rtm_repair_canary_policy as policy
import rtm_repair_canary_score as grade
import rtm_repair_canary_verify as audit
import rtm_repair_dispatch_layer as writer
import rtm_repair_echo_law as law
import torch


class Receipt(unittest.TestCase):
    def test_adjust_only_third_and_restore(self):
        w = np.array([[1.0, 0.0, 0.0], [0.2, 0.6, 0.9]])
        adapter = writer.StatusAdapter(w, 0.05)
        m = layer.Evidence(adapter.unit)
        m.load(layer.KEY)
        rows = np.arange(8)
        sign, y = m(rows, adapter)
        m.replace(-layer.KEY[:, 2])
        opposite, v = m(rows, adapter)
        torch.testing.assert_close(sign, opposite)
        torch.testing.assert_close(y[:, :2], v[:, :2])
        torch.testing.assert_close(y[:, 2].norm(dim=1), torch.full((8,), 0.08))
        self.assertTrue(((v[:, 2] - y[:, 2]).norm(dim=1) > 0.1).all())
        m.replace(layer.KEY[:, 2])
        torch.testing.assert_close(y, m(rows, adapter)[1], rtol=0, atol=0)
        with self.assertRaises(ValueError):
            m.replace(np.zeros(8))

    def test_all_signs_and_orders(self):
        x = layer.rows(64)
        self.assertEqual(len(x), 1024)
        output = policy.unpack(np.arange(1024))
        for row in range(len(x)):
            i, order = divmod(row // 8, 2)
            d, u, z = x[row]
            self.assertEqual(
                output[order, int(d != u) ^ order, int(u > 0), i, int(z > 0)], row
            )

    def test_target_strength_and_learning(self):
        h = np.random.default_rng(6933).standard_normal((768, 12))
        side = np.arange(48) % 2
        means = np.array([[0.8, -5 / 6], [0.59, 0.1]])
        y = layer.labels(side, means)
        for j, (d, u, z) in enumerate(layer.rows(48)):
            which = side[j // 16] ^ (j // 8 % 2)
            current = (d, -d)[which]
            self.assertAlmostEqual(y[j], u * means[int(z > 0), int(current != u)])
        for direct in (True, False):
            params = layer.fit(h, side, means, direct)
            x = layer.matrix(h, params[:2], direct)
            expected = x @ np.linalg.solve(x.T @ x + 0.1 * np.eye(x.shape[1]), x.T @ y)
            np.testing.assert_allclose(
                layer.apply(h, params, direct), expected, rtol=0, atol=1e-10
            )

    def test_reference_score_under_corruption(self):
        h = law.latent()
        mass, first, mu = law.channels(
            h, np.array([[[1] * 4, [-1] * 4], [[-1] * 4, [0] * 4], [[-1] * 4, [0] * 4]])
        )
        fake = {"mass": mass, "mu": mu, "first": first}
        rng = np.random.default_rng(6938)
        choice = rng.integers(-1, 2, (2, 13, 2, 2, 2, 64, 2))
        choice[:, 12] = 0
        _, side, _, _ = src.keys()
        rate = grade.rates(fake, choice, side)
        np.testing.assert_allclose(
            rate, audit.expected(h, choice, side), atol=1e-12, rtol=0
        )
        choice[:, 12] = 1
        with self.assertRaises(ValueError):
            grade.rates(fake, choice, side)

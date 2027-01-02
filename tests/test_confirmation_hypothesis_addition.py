import unittest

import numpy as np

from research.runtime import rtm_hypothesis_addition as add


class HypothesisAddition(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5599)
        self.c = np.array([0.3, 0.2, 0.15, 0.15, 0.1, 0.1])

    def test_basis_and_recovery(self):
        view = self.rng.normal(size=(3, 11, 55))
        view[..., 0] = 1
        phi = add.policy.basis(view)
        psi = add.basis(view)
        self.assertEqual(psi.shape, (3, 11, 96))
        np.testing.assert_array_equal(psi, phi[..., 13:])
        table = self.rng.dirichlet(np.ones(6), len(phi[0, 0]))
        pi, d, c = phi @ table, phi[..., 0], table[0]
        z = self.rng.dirichlet(np.ones(6), add.DIM)
        actual = add.apply(pi, d, c, psi, z)
        rest = phi[..., 1:] @ table[1:]
        mass = psi.sum(-1, keepdims=True)
        want = rest + d[..., None] * ((1 - mass) * c + psi @ z)
        np.testing.assert_allclose(actual, want, rtol=0, atol=1e-15)
        for w, coef in (
            (psi * 0, z),
            (psi, np.broadcast_to(c, z.shape)),
        ):
            np.testing.assert_array_equal(add.apply(pi, d, c, w, coef), pi)
        np.testing.assert_array_equal(add.apply(pi, d * 0, c, psi, z), pi)

    def test_batched_and_scalar_mass(self):
        c = self.rng.dirichlet(np.ones(6), (2, 3))
        d = self.rng.random((2, 3))
        pi = c * d[..., None] + (1 - d[..., None]) / 6
        z = self.rng.dirichlet(np.ones(6), (2, 3, 1))
        psi = self.rng.random((2, 3, 1)) / 2
        out = add.apply(pi, d, c, psi, z)
        for idx in np.ndindex(d.shape):
            ref = add.apply(pi[idx], d[idx], c[idx], psi[idx], z[idx])
            np.testing.assert_array_equal(out[idx], ref)
        both = add.apply(pi, d, c, psi, z[0, 0])
        np.testing.assert_allclose(both, pi + d[..., None] * psi * (z[0, 0] - c))
        np.testing.assert_allclose(
            add.apply(self.c, 1, self.c, [0.5], np.eye(6)[:1]),
            (self.c + np.eye(6)[0]) / 2,
        )

    def test_centered_optimum_and_certificate(self):
        # Choose b so that the full gradient at an interior target has equal
        # components in each row, including the anchor coordinate.
        matrix = self.rng.normal(size=(7, 10))
        gram = matrix.T @ matrix
        target = np.array([[0.2, 0.3, 0.1, 0.1, 0.1, 0.2], [1 / 6] * 6])
        diff = target - self.c
        penalty = 0.05
        rhs = (gram @ diff[:, 1:].ravel()).reshape(2, 5)
        rhs += penalty * (diff[:, 1:] - diff[:, :1])

        def loss(x):
            delta = x - self.c
            free = delta[:, 1:].ravel()
            return (
                free @ gram @ free - 2 * rhs.ravel() @ free + penalty * (delta**2).sum()
            )

        for limit in (1, 4096):
            x, gap, it = add.solve(gram, rhs, self.c, penalty, limit=limit, tol=1e-11)
            self.assertLessEqual(it, limit)
            self.assertGreaterEqual(gap, 0)
            self.assertLessEqual(loss(x) - loss(target), gap + 1e-14)
        self.assertLessEqual(gap, 1e-11)
        np.testing.assert_allclose(x, target, rtol=0, atol=1e-8)

    def test_boundary_and_empty(self):
        for j in (0, 1, 7):
            rows, gap, _ = add.solve(
                np.zeros((5 * j, 5 * j)), np.zeros((j, 5)), self.c, 0.05
            )
            self.assertEqual(gap, 0)
            np.testing.assert_array_equal(rows, np.broadcast_to(self.c, (j, 6)))
        rhs = np.array([[0, 0, 10, 0, 0]])
        z, gap, _ = add.solve(np.eye(5), rhs, self.c, 0.05)
        np.testing.assert_array_equal(z, np.eye(6)[[3]])
        self.assertEqual(gap, 0)

    def test_invalid_inputs(self):
        c = self.c
        for args in (
            (c, 2, c, [0.5], c[None]),
            (c, 1, c, [0.51], c[None]),
            (c, 1, c, [-0.1], c[None]),
            (c, 1, c, [np.nan], c[None]),
            (c, 1, c, [0.5], c),
            (c, 1, c, [0.2, 0.3], c[None]),
            (c, 1, c, [0.2], c[None] * 2),
            (np.eye(6)[0], 1, c, [0.1], c[None]),
        ):
            with self.assertRaises(ValueError):
                add.apply(*args)
        h, b = np.eye(5), np.ones((1, 5))
        for args in (
            (h, b, c * 0, 0.05),
            (h, b, c, 0),
            (h, b, c, np.inf),
            (h, b.ravel(), c, 0.05),
            (h, b * np.nan, c, 0.05),
            (h[:4], b, c, 0.05),
        ):
            with self.assertRaises(ValueError):
                add.solve(*args)

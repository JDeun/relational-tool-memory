import unittest

import numpy as np
from rtm_preserve_project import basis, update


class UpdateTests(unittest.TestCase):
    def test_basis_rank_and_redundancy(self):
        d = np.array([[2, 0, 0, 1], [-4, 0, 0, -2], [1, 1, 0, 0]])
        b = basis(d)
        self.assertEqual(b.shape, (2, 4))
        self.assertEqual(b.dtype, np.float64)
        np.testing.assert_allclose(b @ b.T, np.eye(2), atol=1e-14)
        np.testing.assert_allclose((d @ b.T) @ b, d, atol=1e-14)
        self.assertEqual(basis(np.empty((0, 4))).shape, (0, 4))
        self.assertEqual(basis(np.zeros((7, 4))).shape, (0, 4))

    def test_plain_and_empty_protection(self):
        x = np.array([[1, 0, -1], [2, 0, -2], [0, 3, 1]], dtype=np.float32)
        e = np.array([1, 1, -1])
        expected = np.linalg.pinv(x.astype(float)) @ e
        for mode in ("plain", "project"):
            actual = update(x, e, [], mode)
            self.assertEqual(actual.dtype, np.float64)
            np.testing.assert_allclose(actual, expected, atol=1e-14)
        for mode in ("plain", "project", "ridge"):
            np.testing.assert_array_equal(
                update(np.empty((0, 4)), [], [], mode), np.zeros(4)
            )

    def test_projection_matches_kkt_minimum_norm(self):
        # Independent constrained normal equations solved as one KKT system.
        x = np.array([[1, 1, 0, 1, 1], [1, 2, 1, 0, 1], [2, 3, 1, 1, 2]])
        d = np.array([[1, 2, 1, 1, 0], [0, 0, 1, 1, 1]])
        e = np.array([1, 3, 7])
        kkt = np.block([[x.T @ x, d.T], [d, np.zeros((2, 2))]])
        sol = np.linalg.pinv(kkt) @ np.r_[x.T @ e, 0, 0]
        result = update(x, e, d, "project")
        np.testing.assert_allclose(result, sol[:5], atol=1e-12)
        np.testing.assert_allclose(d @ result, 0, atol=1e-13)
        duplicate = np.vstack((d, -d, d[0] + d[1]))
        np.testing.assert_allclose(
            update(x, e, duplicate, "project"), result, atol=1e-12
        )

    def test_incompatible_requests(self):
        x = [[1, 0, 0], [0, 1, 0]]
        e = [2, -3]
        result = update(x, e, [[1, 0, 0]], "project")
        np.testing.assert_allclose(result, [0, -3, 0], atol=1e-15)
        np.testing.assert_array_equal(update(x, e, np.eye(3), "project"), [0, 0, 0])
        np.testing.assert_array_equal(
            update([[1, 2]], [1], [[2, 4]], "project"), [0, 0]
        )

    def test_near_degenerate_projection(self):
        self.assertEqual(len(basis(np.diag([1, 1e-11]))), 1)
        self.assertEqual(len(basis(np.diag([1, 1e-9]))), 2)
        self.assertEqual(len(basis([[1e-13, 0]])), 0)
        # A tiny allowed component would otherwise amplify a unit edit by 1e11.
        tiny = update([[1, 1e-11]], [1], [[1, 0]], "project")
        np.testing.assert_array_equal(tiny, [0, 0])
        valid = update([[1, 1e-5]], [1], [[1, 0]], "project")
        np.testing.assert_allclose(valid, [0, 1e5], atol=1e-10)

    def test_ridge_matches_primal(self):
        x = np.array([[1, 2, 1, 0], [3, 1, 4, -2]], dtype=float)
        d = np.array([[1, 0, 0, 2], [2, 0, 0, 4]], dtype=float)
        e = np.array([1, -3])
        a = np.vstack((x, d, 1e-3 * np.eye(4)))
        target = np.r_[e, np.zeros(6)]
        ref = np.linalg.lstsq(a, target, rcond=None)[0]
        np.testing.assert_allclose(update(x, e, d, "ridge"), ref, atol=1e-11)

    def test_conflict_orientation_and_invariance(self):
        x = np.eye(2)
        e = [1, -2]
        for d in ([[1, 0]], [[2, 1]], [[0, 0]]):
            np.testing.assert_array_equal(update(x, e, d, "conflict"), e)
        for d in ([[1, 1]], [[7, 7]]):
            corrected = update(x, e, d, "conflict")
            np.testing.assert_allclose(corrected, [1.5, -1.5], atol=1e-14)
            self.assertAlmostEqual(d[0] @ corrected, 0)

    def test_invalid_arguments(self):
        for mode in ("plain", "project", "ridge", "conflict"):
            for args in (
                ([1], [2], []),
                ([[1]], [], []),
                ([[1]], [0], [[0, 1]]),
                ([[np.inf]], [0], []),
                ([[1]], [np.nan], []),
                ([[1]], [[1]], []),
            ):
                with self.assertRaises(ValueError):
                    update(*args, mode)
        for rows in ([], [[1], [2]]):
            with self.assertRaises(ValueError):
                update([[1]], [1], rows, "conflict")
        with self.assertRaises(ValueError):
            update([[1]], [1], [], "other")

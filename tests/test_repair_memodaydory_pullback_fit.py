"""Synthetic linear maps with analytical optima and tiny independent Gram matrices."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_pullback_fit import diagnostics, directions


def _fixture(d=5):
    a = np.array(
        [[0, 0.5, -0.25, 0, 0, 0.875, -0.75, 0], [0, -1, 0, 0.75, 0, 0, 0.375, 0.5]]
    )
    J = np.sin(np.arange(16 * d).reshape(2, 8, d) * 0.2)
    w = np.arange(1, d + 1, dtype=float)
    return a, J, w


class PullbackFitTest(unittest.TestCase):
    def test_signed_and_energy_maxima_against_gram(self):
        for d in (1, 5, 19):
            a, J, w = _fixture(d)
            v0, v1, v2 = directions(a, J, w)
            weighted = np.einsum("ij,ijd->d", a * a, J)
            gram = np.einsum("ij,ijd,ijf->df", a * a, J, J)
            top = np.linalg.eigvalsh(gram)[-1]
            np.testing.assert_allclose(v0, w / np.linalg.norm(w))
            np.testing.assert_allclose(
                v1, weighted / np.linalg.norm(weighted), atol=1e-14
            )
            np.testing.assert_allclose(gram @ v2, top * v2, atol=1e-13)
            self.assertGreaterEqual(v1 @ v2, 0)
            for v in (v0, v1, v2):
                self.assertAlmostEqual(np.linalg.norm(v), 1)
                report = diagnostics(a, J, v, np.zeros_like(a))
                self.assertAlmostEqual(report["energy"], v @ gram @ v)
                self.assertAlmostEqual(report["slope"], v @ weighted / (a * a).sum())
            self.assertAlmostEqual(v2 @ gram @ v2, top)
            self.assertAlmostEqual(v1 @ weighted, np.linalg.norm(weighted))
            flipped = directions(-a, J, w)
            for got, expected in zip(flipped, (v0, v1, v2), strict=True):
                np.testing.assert_allclose(got, expected, atol=1e-14)

    def test_tied_projector_sign_and_orthogonal_reference(self):
        a = np.zeros((1, 8))
        a[0, :2] = 1
        J = np.zeros((1, 8, 4))
        J[0, :2] = [[0, -1, -1, 0], [0, 0, 0, np.sqrt(2)]]
        w = np.zeros(4)
        _, v1, v2 = directions(a, J, w)
        expected = np.array([0, 1, 1, 0]) / np.sqrt(2)
        np.testing.assert_allclose(v2, -expected, atol=1e-14)
        self.assertGreater(v1 @ v2, 0)
        # The same tied subspace, with the total slope orthogonal to column 1.
        J[0, :2] = [[0, 1, 1, np.sqrt(2)], [0, -1, -1, np.sqrt(2)]]
        for rows in (J, J[:, ::-1]):
            weights = np.ones_like(a)
            _, v1, v2 = directions(weights, rows, w)
            np.testing.assert_allclose(v2, expected, atol=1e-14)
            self.assertAlmostEqual(v1 @ v2, 0)

    def test_zero_weight_zero_map_and_opposing_rows(self):
        a, J, w = _fixture()
        for args in ((a * 0, J, w * 0), (a, J * 0, w * 0)):
            for vector in directions(*args):
                np.testing.assert_array_equal(vector, 0)
        report = diagnostics(a * 0, J, w * 0, a)
        self.assertTrue(all(x == 0 for x in report.values()))
        a.fill(1)
        J.fill(0)
        J[0, 0, 2], J[0, 1, 2] = -2, 2
        _, v1, v2 = directions(a, J, w)
        np.testing.assert_array_equal(v1, 0)
        np.testing.assert_allclose(v2, [0, 0, 1, 0, 0])

    def test_boundary_membership_and_signed_crossings(self):
        a = np.array([[0.5, -0.5, 0.5, 0.5, 0.5, 0.5, 0, 0]])
        J = np.array(
            [
                [
                    [0.25, 0],
                    [0.25, 0],
                    [0, 0.5],
                    [-0.25, 0],
                    [0, 0],
                    [-1.5, 0],
                    [1, 0],
                    [0, 1],
                ]
            ]
        )
        s = np.array([[0.125, 0.25, 0.03, 0.375, 0.25, 0.25, 0.25, -0.25]])
        report = diagnostics(a, J, np.array([1.0, 0]), s)
        self.assertEqual(
            report,
            {
                "slope": -1.25 / 6,
                "energy": 3 * 0.125**2 + 0.75**2,
                "active": 6,
                "withinBound": 6,
                "withinStep": 5,
                "add": 1,
                "lose": 1,
            },
        )
        json.dumps(report, allow_nan=False)
        self.assertEqual(diagnostics(a, J, np.zeros(2), s)["add"], 0)

    def test_invalid_arrays_and_overflow(self):
        a, J, w = _fixture()
        for args in (
            (a[:1], J, w),
            (a, J[:, :, :0], w),
            (a, J, w[:-1]),
            (a, J.astype(np.float32), w),
            (a * np.nan, J, w),
            (a, J, w * np.nan),
            (a * 1e300, J, w),
            (a * 1e-300, J, w),
            (a * 4, J * 1e308, w),
        ):
            with self.assertRaises(ValueError):
                directions(*args)
        v = w / np.linalg.norm(w)
        for args in (
            (a, J, w, a),
            (a, J, v, a[:, 1:]),
            (a, J, v, a, -1.0),
            (a, J, v, a, np.nan),
            (a, J * 1e200, v, a),
        ):
            with self.assertRaises(ValueError):
                diagnostics(*args)

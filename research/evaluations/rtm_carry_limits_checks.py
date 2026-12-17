"""Check affine projection, optimality certificates and ragged decisions."""

import unittest

import numpy as np
import rtm_carry_limits as study


class DecisionTests(unittest.TestCase):
    def test_interior_edge_and_point(self):
        v = np.array(
            [
                [[0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]],
                [[0.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0]],
                [[0.5] * 4, [0.5] * 4],
            ]
        )
        y = np.array([[0.3, 0.4], [1.0, 1.0], [0.0, 1.0]])
        hard, loss, gap = study.bound(v, y)
        np.testing.assert_allclose(loss, [0.0, 0.5, 0.5], atol=1e-12)
        np.testing.assert_allclose(gap, 0, atol=1e-12)
        self.assertGreater(hard[0], loss[0])

    def test_oracle_relaxation(self):
        rng = np.random.default_rng(1572)
        v = rng.random((12, 7, 4))
        y = rng.random((12, 7))
        _, loss, gap = study.bound(v, y)
        w = rng.dirichlet(np.ones(4), 1000)
        sampled = ((v @ w.T - y[..., None]) ** 2).sum(1).min(1)
        self.assertTrue(np.all(loss - gap <= sampled + 1e-12))
        self.assertLess(gap.max(), 1e-10)
        for alt in (v[..., ::-1],):
            np.testing.assert_allclose(study.bound(alt, y)[1], loss, rtol=0, atol=1e-12)

    def test_receipts_do_not_cross_histories(self):
        y = np.arange(8).reshape(2, 4)
        v = np.repeat(y[..., None], 4, -1)
        marks = np.array([[1, 1, 0, 0], [1, 0, 1, 1]], dtype=bool)
        pred, target = study.pack(v, y, marks)
        np.testing.assert_array_equal(
            target, [[0, 0, 0], [1, 2, 3], [4, 5, 0], [6, 0, 0], [7, 0, 0]]
        )
        np.testing.assert_array_equal(pred[..., 0], target)
        self.assertTrue((study.bound(pred, target)[1] == 0).all())

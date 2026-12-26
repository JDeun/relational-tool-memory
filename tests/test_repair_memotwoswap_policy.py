"""Assumptions used by the account routing and calibration experiments."""

import unittest

import numpy as np
from rtm_repair_memotwoacct_policy import address, bind, gram
from rtm_repair_memotwoswap_policy import calibrate, combine


class Case(unittest.TestCase):
    def test_deleted_block_equals_refitting(self):
        rng = np.random.default_rng(4692)
        x = rng.normal(size=(60, 19))
        y = rng.choice([-1.0, 1.0], size=len(x))
        gram = x @ x.T
        fold = rng.permutation(np.arange(len(x)) % 6)
        _, cal, threshold = calibrate(gram, y, fold)
        direct = np.empty_like(cal)
        for f in range(6):
            train = fold != f
            reg = np.linalg.solve(
                x[train].T @ x[train] + 0.1 * np.eye(x.shape[1]), x[train].T @ y[train]
            )
            direct[~train] = x[~train] @ reg
        np.testing.assert_allclose(cal, direct, atol=1e-10, rtol=0)
        self.assertAlmostEqual(threshold, max(0.0, direct[y < 0].max()))

    def test_antisymmetry_and_no_mirror_for_ordinary(self):
        c = np.array([0.9, 0.5, -1.0, 0.3, -0.7])
        p = np.array([0.6, 0.7, 0.8, 0.2, 0.9])
        s = combine(c, c, p, p, 0.4, np.array([1, 0, 3, 2]), np.stack([c, p], 1))
        np.testing.assert_allclose(s[:, 0, 0], [0.2, -0.2, -0.65, 0.65, -0.7])
        np.testing.assert_allclose(s[:, 0, 1], [0.2, 0.2, -0.2, -0.2, 0.5])
        np.testing.assert_allclose(s[:, 7, 1], [-1, -1, -0.2, -0.2, 0.5])

    def test_embedding_center_is_training_only(self):
        rng = np.random.default_rng(82)
        features = rng.normal(size=(35, 3, 5))
        sign = rng.choice([-1, 1], size=24)
        baseline = bind(features, sign)
        features[-1] *= -100
        np.testing.assert_allclose(bind(features, sign)[:-1], baseline[:-1])

    def test_missing_or_duplicate_address(self):
        parts = np.array(
            [["K17", "M42"], ["M42", "K17"], ["K17", "K17"], ["M42 K17", ""], ["", ""]]
        )
        named, account = address(parts)
        np.testing.assert_array_equal(named, [1, 1, 0, 0, 0])
        np.testing.assert_array_equal(account[named], [0, 1])

    def test_character_kernel_exact(self):
        x = np.array([" 반복 반복  ", "반복 반복", "", "other"])
        k, idx = gram(x)
        m = k[idx[:, None], idx]
        np.testing.assert_allclose(
            m, [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]]
        )

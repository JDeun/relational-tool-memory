"""No future evidence, replay thresholds, and strata validation."""

import unittest

import numpy as np
import rtm_trust_blind_record_score as test


class Blind(unittest.TestCase):
    def test_prefix(self):
        rng = np.random.default_rng(134301)
        d = rng.normal(size=(12, 64))
        orig = test.study.policies(d)
        for t in range(1, 64):
            alt = d.copy()
            alt[:, t:] = rng.normal(size=alt[:, t:].shape)
            for k, w in test.study.policies(alt).items():
                np.testing.assert_array_equal(w[:, :t], orig[k][:, :t])
        np.testing.assert_array_equal(orig["lag"][:, 1:], orig["posterior"][:, :-1])

    def test_suspension(self):
        z = test.study.policies(np.array([[0.0, -8.0, 8.0, 8.0, -8.0, -8.0, 16.0]]))
        np.testing.assert_array_equal(
            z["hysteresis"], [[0.5, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0]]
        )
        self.assertEqual(
            test.returns(z["posterior"]), {"histories": 1, "suspended": 1, "resumed": 1}
        )

    def test_strata(self):
        rng = np.random.default_rng(134401)
        mask = np.stack([rng.permutation(16) < 8 for _ in range(8)]).reshape(4, 32)
        idx = test.indices(mask)
        np.testing.assert_array_equal(
            idx.reshape(16, 8) // 16, np.repeat(np.arange(8), 16).reshape(16, 8)
        )
        np.testing.assert_array_equal(
            mask.ravel()[idx], np.tile(np.repeat([True, False], 8), 8)
        )
        np.testing.assert_array_equal(np.sort(idx), np.arange(128))
        counts = test.draws()
        np.testing.assert_allclose(counts.reshape(-1, 16, 8).sum(2), 1 / 16)

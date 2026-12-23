"""Check paired policy tallies and detect stale order selection."""

import unittest

import numpy as np
from rtm_repair_memodayreuse_score import grade
from rtm_repair_memodayreuse_session import ask
from rtm_repair_memodayreuse_verify import behavior, resample


class ReuseTest(unittest.TestCase):
    def test_coupled_intervals(self):
        rng = np.random.default_rng(111)
        x = rng.integers(8, size=(2, 256, 5, 32))
        x[:, :, 4] = x[:, :, 4, :1]
        days = np.column_stack((np.arange(32) % 8, (np.arange(32) + 1) % 8))
        p = rng.permutation(256)
        x[0, :, 2] = days[:, ((p // 2) ^ p) % 2].T
        z = grade(x, p, days)
        np.testing.assert_array_equal(z["accuracy"][0, :, 2], 1)
        np.testing.assert_array_equal(z["advantage"], [True, False])
        for j in range(2):
            raw = {"off": x[j, :, 4, 0], "grid": x[j, :, :4, None]}
            np.testing.assert_allclose(
                resample(raw, z["target"], p), z["accuracyInterval"][j]
            )

    def test_exhaustive_preferences(self):
        a, b = np.indices((8, 8))
        scores = behavior(np.stack([a, b, np.zeros_like(a)]))
        np.testing.assert_array_equal(scores, [[56, 0, 0], [0, 56, 0], [7, 7, 42]])

    def test_role_invalidation(self):
        class Receipts:
            def fetch(self, p, o):
                return ["notice"], ["opposite"], np.array([[0, o[0]]])

        select = np.array([1], np.uint8)

        def query(roles, order):
            return ask(Receipts(), roles, 0, order, None, None, False, select, "cpu")

        self.assertEqual(query(("notice", "opposite"), 2), 2)
        self.assertEqual(query(("notice", "opposite"), 4), 4)
        with self.assertRaises(ValueError):
            query(("opposite", "notice"), 2)

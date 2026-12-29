import unittest

import numpy as np
import rtm_repair_memodaydory_dewbrookwren as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(202556001 + 50)
        for k in range(8):
            m.trial(202556001 + 100 * k, k, trained, 32)

    def test_group(self):
        F = np.array([[r >> j & 1 for j in range(6)] for r in range(64)], bool)
        X = np.tile(F, (8, 1))
        rows = np.repeat(np.arange(8), 64)
        meta = np.eye(8, dtype=bool)
        R = np.tile(np.array([0.8, 0.2]), (2, 4, 1))
        y = (1.0 - 2 * meta[rows, 3]) * (1.0 - 2.0 * X[:, 2])
        self.assertEqual(m.discover(R, meta, (X, rows, y)), 3)

    def test_empty(self):
        R = np.full((2, 4, 2), 0.5)
        meta = np.zeros((8, 8), bool)
        obs = np.ones((3, 6), bool), np.zeros(3, int), np.ones(3)
        np.testing.assert_array_equal(m.fit(R, meta, obs, 0), 0)

    def test_random_streams(self):
        from unittest.mock import patch

        z = 202556020
        make = np.random.default_rng
        roots = set()

        def track(root):
            if isinstance(root, np.random.Generator):
                return make(root)
            if isinstance(root, np.random.SeedSequence):
                roots.add((root.entropy, root.spawn_key))
            else:
                roots.add((int(root), ()))
            return make(root)

        with patch.object(np.random, "default_rng", track):
            trained = m.a.c.fit(z + 50)
            fit = roots.copy()
            roots.clear()
            for k in (0, 7):
                m.trial(z + 100 * k, k, trained, 32)
        self.assertEqual(fit, {(z + 50 + u, ()) for u in (2000, 10000, 20000)})
        self.assertFalse(fit & roots)
        for k in (0, 7):
            for offset in (
                0,
                10000,
                14000,
                16000,
                19000,
                20000,
                22000,
                24000,
                26000,
                27000,
                28000,
                29000,
                30000,
            ):
                self.assertIn((z + 100 * k + offset, ()), roots)
            children = {spawn for value, spawn in roots if value == z + 100 * k + 31000}
            self.assertEqual(children, {(x,) for x in (0, 1, 2, 3, 4, 5, 6, 7, 8, 10)})

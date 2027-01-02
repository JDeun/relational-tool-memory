import unittest

import numpy as np
import rtm_repair_memodaydory_coralbrooklark as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(205356001 + 50)
        for k in range(8):
            m.trial(205356001 + 100 * k, k, trained, 32)

    def test_mask(self):
        pub = np.arange(13)
        pred = np.where(pub % 2 == 0, pub, 42)
        keep = m.anchor(pred, pub)
        self.assertEqual(keep.nbytes, 2)
        np.testing.assert_array_equal(m.unpack(keep, len(pub)), pub % 2 == 0)

    def test_likelihood(self):
        for r in (0.55, 0.74, 0.95):
            for p in (0.01, 0.1, 0.5, 0.99):
                s = p * (2 * r - 1) / r
                self.assertAlmostEqual(s + (1 - s) * m.update(p, r), p)

    def test_branch(self):
        for k in (0, 4):
            states, n = m.changes(205356023 + 100 * k, k)
            self.assertGreater(n, 1)
            self.assertEqual(len(states), 6)

    def test_random_streams(self):
        from unittest.mock import patch

        z = 205356020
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

import unittest

import numpy as np
import rtm_repair_memodaydory_ashwaterjay as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(200156001 + 50)
        for k in range(8):
            m.trial(200156001 + 100 * k, k, trained, 32)

    def test_hidden(self):
        z = 200156001
        for k in range(4):
            h = m.b.w.experience(z + 100 * k, k, 0.35)
            _bundle, info, score = m.prepare(z + 100 * k, k, h)
            self.assertNotIn("verification", info)
            self.assertTrue(callable(score))
            self.assertEqual(len(score()), 5)

    def test_random_streams(self):
        from unittest.mock import patch

        z = 200156020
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
            self.assertEqual(
                children, {(x,) for x in (0, 1, 2, 3, 4, 7, 8, 13, 14, 16, 18, 21)}
            )

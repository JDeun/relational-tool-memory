import unittest

import numpy as np
import rtm_repair_memodaydory_marigoldrail as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(201356001 + 50)
        for k in range(8):
            m.trial(201356001 + 100 * k, k, trained, 32)

    def test_ledger(self):
        X = np.zeros((5, 6), bool)
        log = m.Ledger(1, (X, np.zeros(5, int), np.arange(5) % 3 - 1))
        v = log.hist.copy()
        ids = np.array([0])
        log.revise(ids, X[:1], ~X[:1])
        self.assertFalse(np.array_equal(log.hist, v))
        with self.assertRaises(ValueError):
            log.revise(ids, X[:1], ~X[:1])
        with self.assertRaises(ValueError):
            log.revise(np.array([0, 0]), ~X[:2], X[:2])
        log.revise(ids, ~X[:1], X[:1])
        np.testing.assert_array_equal(log.hist, v)

    def test_compression(self):
        R, F, _, ask, _ = m.p.site(201356002, 1)
        obs = m.p.collect(201356002, R, ask)
        log = m.Ledger(F.size // 6, obs)
        for u, v in zip(m.evidence(R, log.hist), m.r.evidence(R, obs)):
            np.testing.assert_allclose(u, v, rtol=0, atol=2e-12)

    def test_random_streams(self):
        from unittest.mock import patch

        z = 201356020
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
            self.assertEqual(children, {(x,) for x in (0, 1, 7, 8, 10)})

import unittest

import numpy as np
import rtm_repair_memodaydory_snowcaperobin as s


class TestHidden(unittest.TestCase):
    def test_grad(self):
        r = np.random.default_rng(157656001)
        base = [r.normal(size=shape) * 0.3 for shape in [(11, 32), (32, 32), (32, 4)]]
        v = r.normal(size=(4, 32)) * 0.3
        h = r.normal(size=(16, 11))
        d = r.normal(size=(16, 4))
        z = r.random(16)
        y = r.integers(4, size=16)
        for key in ("base", *s.NAMES):

            def loss(key=key):
                p, _ = s.forward(base, h, d, z, v, key)
                return -np.log(p[np.arange(16), y]).mean()

            p, cache = s.forward(base, h, d, z, v, key)
            grads = s.backward(base, h, d, z, p, y, cache, key)
            for a, g in zip(base if key == "base" else [v], grads):
                pos = np.unravel_index(abs(g).argmax(), g.shape)
                old = a[pos]
                a[pos] = old + 1e-6
                left = loss()
                a[pos] = old - 1e-6
                right = loss()
                a[pos] = old
                self.assertAlmostEqual((left - right) / 2e-6, g[pos], places=6)

    def test_holdout(self):
        x = np.arange(60) % 4
        for k in [True, False]:
            gen, _y = s.general(x, x % 2, k)
            self.assertTrue(np.all(((x + gen.right) % 4 == 3) == k))

    def test_scores(self):
        model = s.train(157656010, n=256, steps=(12, 8))
        for k in s.q.CASES:
            result = s.trial(157656110 + k, k, model, 32)
            self.assertEqual(result["scores"]["memory"], result["scores"]["direct"])
            if k in (4, 6):
                self.assertEqual(result["changes"], [0, 0, 0])

"""Independent score reconstruction and upper-bound tests."""

import unittest

import numpy as np
import rtm_repair_binding_data as data
import rtm_repair_binding_policy as main
import rtm_repair_binding_run as run
import rtm_repair_binding_verify as check


class BindingBound(unittest.TestCase):
    def test_fully_opposed(self):
        x = np.ones((2, 6, 48))
        x[:, 1] = -1
        k = np.tile([1, -1], 24)
        r = check.bound(x, k)
        self.assertFalse(r["guaranteed"].any())
        np.testing.assert_array_equal(r["wins"], [24, 24])
        np.testing.assert_array_equal(r["losses"], [24, 24])
        np.testing.assert_array_equal(r["ceiling"], [1, 1])
        self.assertFalse(r["excluded"].any())

    def test_exhaustive_interval(self):
        rng = np.random.default_rng(688401)
        x = rng.choice([-2, -1, -1e-12, 0, 1e-12, 1, 2], size=(2, 6, 48))
        k = rng.choice([-1, 1], size=48)
        out = check.bound(x, k)
        grid = np.arange(129) / 128
        t = x[:, 1, :, None]
        z = (t * (1 - grid) + x[:, 0, :, None] * grid) * k[:, None]
        best = np.where(abs(z) <= 1e-12, 0.5, z > 0).max(-1).mean(-1)
        np.testing.assert_allclose(best, out["ceiling"])
        same = np.all(np.sign(z) == np.sign(t * k[:, None]), axis=-1)
        self.assertTrue(same[out["guaranteed"]].all())
        with self.assertRaises(ValueError):
            check.bound(x, k * 0)

    def test_reconstructed_scores(self):
        d = data.prepare()
        pairs = d["trainPairs"]
        y = main.labels(pairs)
        tok = check.letters(d["prompt"], y)
        np.testing.assert_allclose(tok, main.lexical(d["prompt"], y), atol=1e-10)
        rng = np.random.default_rng(688402)
        g = rng.normal(size=(96, 2, 2, 37)).astype(np.float32)
        r = run.learn(g[:48], pairs)
        r.update(
            gradient=g,
            signed=rng.normal(size=(48, 2, 2, 2, 2, 2)).astype(np.float32),
            base=rng.normal(size=(96, 2, 2, 2)).astype(np.float32),
            sites=np.broadcast_to(np.arange(4), (96, 2, 2, 4)),
            ordinaryError=np.zeros(6),
            ordinaryFirst=np.ones(6),
            ordinaryLast=np.ones(6),
        )
        primary, _, _ = main.predict(r, pairs, tok)
        error, replay = check.verify(r, pairs, y, tok)
        self.assertLess(error, 1e-10)
        np.testing.assert_allclose(primary, replay, atol=1e-10, rtol=0)
        r["coef"][0] += 1e-5
        with self.assertRaises(ValueError):
            check.verify(r, pairs, y, tok)

    def test_no_lift_from_equal_scores(self):
        x = np.ones((2, 6, 48))
        r = check.bound(x, np.ones(48))
        self.assertTrue(r["guaranteed"].all())
        self.assertTrue(r["excluded"].all())
        self.assertFalse(r["changed"].any())

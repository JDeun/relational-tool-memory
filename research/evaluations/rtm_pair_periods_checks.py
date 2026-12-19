"""R877–882. Temporal separation, signed provenance and calibration uncertainty."""

import unittest

import numpy as np
import rtm_pair_interval as interval
import rtm_pair_intervene as intervene
import rtm_pair_resample as sim

trial = sim.periods


class Periods(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(877)
        self.mass = rng.dirichlet(np.ones(4), size=(6, 8)).reshape(6, 8, 2, 2)
        self.signals = np.array(
            [[14, 3, 0, 0, 1], [5, 2, 1, 1, 0], [9, 1, 0, 0, 0], [12, 4, 1, 1, 1], [0, 0, 1, 0, 1], [64, 16, 0, 1, 0]]
        )
        self.x = np.stack(
            [trial.states(m, p, c, bits) for m, (p, c, *bits) in zip(self.mass, self.signals, strict=True)]
        )
        self.y = rng.integers(2, size=(6, 8))

    def test_origin_and_time(self):
        for m, x, (a, c, *s) in zip(self.mass, self.x, self.signals, strict=True):
            np.testing.assert_array_equal(x[:, :8], trial.states(m, a, 16 - c, s)[:, :8])
            np.testing.assert_allclose(
                trial.states(m[:, ::-1], a, c, [1 - z for z in s]).reshape(8, 2, 2, 2, 2)[:, :, :, ::-1],
                x.reshape(8, 2, 2, 2, 2),
                rtol=0,
                atol=1e-12,
            )
            modified = m.copy()
            modified[2:] = modified[2:, ::-1]
            np.testing.assert_array_equal(x[:2], trial.states(modified, a, c, s)[:2])
            np.testing.assert_allclose(
                2 * x.reshape(8, 2, 4, 2)[..., 1].sum(-1), trial.reference(m, a, c, s), rtol=0, atol=1e-12
            )

    def test_regenerate(self):
        p = sim.predict(self.mass, self.signals)
        for k, j in (("adapt", 8), ("old", 0)):
            np.testing.assert_allclose(p[k], 2 * self.x[..., j + 1 : j + 8 : 2].sum(-1), rtol=0, atol=1e-12)
        truth = np.array([[True, False, True]])
        first = sim.generate(truth)
        opposite = sim.generate(~truth)
        np.testing.assert_array_equal(first[..., :2], opposite[..., :2])
        np.testing.assert_array_equal(first[..., 2:], 1 - opposite[..., 2:])

    def test_oracle(self):
        x = self.x
        a = interval.strength.forecast(x, 0)
        b = interval.strength.forecast(x, 2)
        common, free = sim.worlds.closest(a, b, self.y)
        self.assertTrue(np.all(((free - self.y) ** 2).mean(-1) <= ((common - self.y) ** 2).mean(-1) + 1e-12))
        u, v = sim.worlds.closest(a, a, self.y)
        np.testing.assert_array_equal(u, v)
        np.testing.assert_array_equal(v, a)

    def test_shared_strength(self):
        lo, hi = interval.bounds(self.x, self.y, n=4)
        finer, limit = interval.bounds(self.x, self.y, n=32)
        self.assertTrue(np.all(lo <= finer + 1e-12))
        self.assertTrue(np.all(hi >= limit - 1e-12))
        flat = np.tile(self.x[..., :8], (1, 1, 2))
        np.testing.assert_allclose(interval.bounds(flat, self.y, n=8), 0, rtol=0, atol=1e-12)

    def test_intervention(self):
        first = self.x[:, 0]
        old, now = (2 * first[:, i + 1 : i + 8 : 2].sum(-1) for i in (0, 8))
        scores = intervene.scores(first, {"base": now, "removed": now})
        r, off, on, p = intervene.decode(first)
        expected = (1 - r) * (off - p) ** 2 + r * (on - p) ** 2
        np.testing.assert_allclose(scores["value"], expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(scores["recent"], np.abs(now - old), rtol=0, atol=1e-12)
        np.testing.assert_array_equal(scores["removed"], np.zeros_like(p))


class Staged(unittest.TestCase):
    def test_distinct(self):
        import rtm_pair_staged as policy

        now = np.array([8, 8, 4, 4, 1, 0, 0, 0])
        later = np.array([7, 3, 4, 4, 1, 0, 0, 0])
        a, b = policy.staged(now, later)
        np.testing.assert_allclose(a, [0.5, 0.5, 0, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(b, [0.5, 0, 0.25, 0.25, 0, 0, 0, 0])
        a2, b2 = policy.staged(now, np.zeros(8))
        np.testing.assert_array_equal(a, a2)
        np.testing.assert_allclose(b2, (1 - a) / 7)
        x, y = policy.staged(np.ones(8), np.ones(8))
        np.testing.assert_allclose(x + y, 0.25)

    def test_no_retroactive_correction(self):
        import rtm_pair_staged as policy

        scores = np.zeros((8, 2))
        scores[0, 0] = 1
        scores[1, 1] = 1
        base = np.ones((8, 8))
        out = policy.losses({"score": scores}, base, np.zeros_like(base))
        np.testing.assert_allclose(out["scoreStaged"], [0, 0.125, 1, 1, 1, 1, 1, 1])
        np.testing.assert_allclose(out["score"].sum(), 6)

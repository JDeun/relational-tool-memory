import unittest

import numpy as np
import rtm_carry_online_budget_stream_interval as m


class IntervalTests(unittest.TestCase):
    def test_boundary_and_order(self):
        z = np.array(
            [
                [0.2, 0.2, 0.2, 0.2, 0.2, 0.2],
                [0.3, 0.3, 0.3, 0.3, 0.3, 0.2],
                [0.5, 0.5, 0.5, 0.5, 0.5, 0.2],
            ]
        )
        odds = np.array([0.1, 0.2, 0.4, 0.5, 0.6, 0.2])
        for i in (0, 1, 2):
            np.testing.assert_array_equal(
                m.inside(np.roll(z, i, 0), odds), [False, True, True, True, False, True]
            )
        with self.assertRaises(ValueError):
            m.inside(z + 1, odds)

    def test_sum_over_segments(self):
        rng = np.random.default_rng(5383)
        n = 40
        z = rng.random((3, n))
        o = rng.random(n)
        k = rng.integers(24, size=(3, n)) + 24 * (np.arange(n) % 2)
        w = rng.random((3, n))
        s = rng.normal(size=(5, 3, n))
        v = rng.normal(size=(5, 3, n))
        window = rng.integers(2, size=(6, n)).astype(float)
        x = m.Split()
        ix = 0, 1, 1, 0, 3
        x(ix, z, o, k, v, s, w, window)
        np.testing.assert_allclose(
            x.scores[ix].sum(0), window @ np.einsum("srn,rn->ns", s, w), atol=1e-13
        )
        np.testing.assert_allclose(x.mass[ix].sum((0, 2)), window @ w.sum(0))
        for i, row in enumerate(window):
            np.testing.assert_allclose(
                x.terms[ix].sum(0)[i],
                m.archive.pooled.reduce_terms(k, v, row),
                atol=1e-13,
            )

    def test_archive_axes(self):
        split = m.Split()
        split.calls.fill(5)
        split.mass[..., 0, :, 0] = 1
        split.mass[..., 1, :, 1] = 3
        split.terms[..., 3, 1, 0, 1, 50] = 12
        split.scores[..., 2, 0, 1, 3] = 2
        d = dict.fromkeys(
            (
                "train",
                "arms",
                "windows",
                "env",
                "schedules",
                "rates",
                "methods",
                "counts",
            )
        )
        d["terms"] = np.zeros((4, 2, 2, 2, 6, 4, 2, 74))
        d["terms"][..., 0, 3, 1, 50] = 12
        d["scores"] = np.zeros((4, 2, 2, 2, 6, 4, 5))
        d["scores"][..., 1, 2, 3] = 2
        result = m.summarize(split, d, np.full((4, 2, 2), 4))
        self.assertEqual(result["massError"], 0)
        self.assertEqual(result["error"], 0)
        self.assertEqual(result["meanSquare"][3], [0, 4])
        np.testing.assert_array_equal(result["insideShare"], 0.75)

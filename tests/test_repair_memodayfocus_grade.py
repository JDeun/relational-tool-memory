"""Synthetic subject conflicts and independent English/Korean family draws."""

import unittest

import numpy as np
from rtm_repair_memodayfocus_grade import grade, recount


class FocusGradeTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(311)
        self.y = rng.integers(8, size=(256, 32, 4))
        self.p = np.broadcast_to(self.y, (2, 3, 18, 256, 32, 4)).copy()
        self.conflict = rng.random(self.y.shape).argsort(axis=-1) < 2

    def _both(self):
        args = self.p, self.y, self.conflict
        result, alt = grade(*args), recount(*args)
        shapes = {
            "rate": (2, 3, 18),
            "byLanguage": (2, 2, 3, 18),
            "bySeed": (2, 3, 3, 18),
            "delta": (2, 3, 17),
            "interval": (2, 3, 17, 2),
        }
        self.assertEqual(result.keys(), shapes.keys())
        self.assertEqual(alt.keys(), shapes.keys())
        for k, shape in shapes.items():
            self.assertEqual(result[k].shape, shape)
            np.testing.assert_allclose(result[k], alt[k], rtol=0, atol=1e-12, err_msg=k)
        return result

    def test_independent_languages_paired_arms(self):
        # Opposite errors in the same numbered families cancel if paired incorrectly.
        family = np.arange(256) // 8
        ko = np.arange(256) // 4 % 2 == 1
        self.p[:, :, 0, (family < 11) & ko] ^= 1
        self.p[:, :, 17, (family < 11) & ~ko] ^= 1
        self.p[:, :, 1] = self.p[:, :, 0]
        result = self._both()
        np.testing.assert_array_equal(result["delta"][..., -1], 0)
        np.testing.assert_array_equal(result["interval"][..., 0, :], 0)
        ids = np.random.default_rng(870204).integers(32, size=(4096, 2, 32))
        gap = ((ids[:, 0] < 11).sum(axis=1) - (ids[:, 1] < 11).sum(axis=1)) / 64
        bounds = np.quantile(gap, [0.025, 0.975])
        self.assertLess(bounds[0], 0)
        self.assertGreater(bounds[1], 0)
        np.testing.assert_array_equal(
            result["interval"][..., -1, :], np.broadcast_to(bounds, (2, 3, 2))
        )

    def test_metrics_languages_and_seeds(self):
        self.p[0, :, 1] ^= self.conflict
        self.p[0, :, 2] ^= ~self.conflict
        self.p[1, 0, 0, np.arange(256) // 4 % 2 == 1] ^= 1
        result = self._both()
        np.testing.assert_array_equal(
            result["rate"][0, :, :3], [[1, 0.5, 0.5], [1, 0, 1], [1, 1, 0]]
        )
        np.testing.assert_array_equal(result["byLanguage"][1, 0], 1)
        np.testing.assert_array_equal(result["byLanguage"][1, 1, :, 0], 2 / 3)
        np.testing.assert_array_equal(result["bySeed"][1, 0, :, 0], 0.5)
        np.testing.assert_array_equal(result["bySeed"][1, 1:], 1)
        np.testing.assert_array_equal(result["delta"][1], -1 / 6)

    def test_reordered_states(self):
        rng = np.random.default_rng(999)
        self.p = rng.integers(8, size=self.p.shape)
        a = self._both()
        cols = rng.permutation(4)
        b = grade(self.p[..., cols], self.y[..., cols], self.conflict[..., cols])
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])

    def test_invalid_inputs(self):
        p, y, c = self.p, self.y, self.conflict
        bad = c.copy()
        bad[16, 7] = True
        for fn in (grade, recount):
            for args in (
                (p[:, :, :17], y, c),
                (p, y.astype(float), c),
                (p, y - 8, c),
                (p, y, c.astype(int)),
                (p, y, bad),
            ):
                with self.assertRaises(ValueError):
                    fn(*args)

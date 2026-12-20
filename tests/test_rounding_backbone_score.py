"""R5777 checks for paired comparisons and the sealed holdout."""

import unittest

import numpy as np
import rtm_rounding_backbone_score as s


class BackboneScore(unittest.TestCase):
    def test_shared_seeds_are_not_new_histories(self):
        loss = np.random.default_rng(102).normal(size=(2, 3, 18, 2048))
        gain, se = s.sampling_error(loss)
        delta = loss[1, 0, 4] - loss[1, 0, 0]
        self.assertAlmostEqual(gain[1, 0, 4], delta.mean())
        expected = (
            sum(group.var(ddof=1) / 512 for group in np.split(delta, 4)) ** 0.5 / 4
        )
        self.assertAlmostEqual(se[1, 0, 4], expected)
        self.assertTrue((se[:, :, 0] == 0).all())

    def test_every_control_counts(self):
        gap = np.full((2, 3, 18), 0.001)
        gap[..., 0] = 0
        ok = np.ones((2, 3), dtype=bool)
        self.assertTrue(s.gate(gap, ok, ok).all())
        for j in range(1, 18):
            example = gap.copy()
            example[0, 0, j] = 0.000999
            self.assertEqual(s.gate(example, ok, ok).sum(), 5)
        self.assertFalse(s.gate(gap, ~ok, ok).any())
        self.assertFalse(s.gate(gap, ok, ~ok).any())

    def test_equal_controls(self):
        with np.load(s.DEST.with_suffix(".npz")) as d:
            np.testing.assert_array_equal(
                d["probabilities"][0, :, 7:], d["probabilities"][1, :, 7:]
            )
            for k in [3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]:
                np.testing.assert_allclose(
                    d["probabilities"][0, :, k],
                    d["probabilities"][1, :, k],
                    atol=1e-8,
                    rtol=0,
                )
                np.testing.assert_array_equal(
                    d["choices"][0, :, k], d["choices"][1, :, k]
                )
            loss = d["obs"][..., 0]
            self.assertTrue((loss + 1e-12 >= d["ideal"]).all())
            np.testing.assert_allclose(
                loss, d["obs"][..., 3] + 0.02 * d["obs"][..., 2], rtol=0, atol=1e-12
            )
            np.testing.assert_array_equal(d["rates"], d["path"][:, 32])
            self.assertTrue(d["restored"].all())
            self.assertTrue((d["shifts"][:, :, 0] > 0).all())

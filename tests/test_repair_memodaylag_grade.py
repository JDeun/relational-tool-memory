"""Synthetic reversal boundaries, paired resampling and equal stream weights."""

import unittest

import numpy as np
from rtm_repair_memodaylag_grade import PERIODS, grade, recount


class TestLagGrade(unittest.TestCase):
    def setUp(self):
        self.hits = np.ones((2, 3, 3, 2, 128, 64, 8), dtype=bool)
        self.start = 8 + np.arange(128) % 8
        self.end = 47 - np.arange(128) % 8

    def _both(self):
        args = self.hits, self.start, self.end
        out = grade(*args)
        alt = recount(*args)
        self.assertEqual(out.keys(), alt.keys())
        self.assertEqual(out["rate"].shape, (2, 2, 8, 3))
        self.assertEqual(out["delta"].shape, (2, 2, 8, 2))
        self.assertEqual(out["interval"].shape, (2, 2, 8, 2, 2))
        for k in out:
            np.testing.assert_allclose(out[k], alt[k], rtol=0, atol=1e-14, err_msg=k)
        return out

    def test_stream_mean_and_boundaries(self):
        self.assertEqual(
            PERIODS,
            (
                "all",
                "before",
                "reversed",
                "onset",
                "late",
                "returned",
                "recovery",
                "settled",
            ),
        )
        a, b = self.start, self.end
        for j, (left, right) in enumerate(zip(a, b, strict=True)):
            # Exactly one error time in each subperiod. Only one seed errs.
            self.hits[0, 2, 1, 1, j, [left - 1, left, left + 4, right, right + 4]] = (
                False
            )
            # Stable regime still uses the paired reversal clock.
            self.hits[1, :, 0, 0, j, right : right + 4, :2] = False
        out = self._both()
        expected = np.zeros((2, 2, 8, 2))
        expected[0, 1, :, 0] = (
            np.array(
                [
                    5 / 64,
                    (1 / a).mean(),
                    (2 / (b - a)).mean(),
                    1 / 4,
                    (1 / (b - a - 4)).mean(),
                    (2 / (64 - b)).mean(),
                    1 / 4,
                    (1 / (60 - b)).mean(),
                ]
            )
            / 3
        )
        expected[1, 0, [0, 5, 6], :] = -np.array(
            [1 / 64, (1 / (64 - b)).mean(), 1 / 4]
        )[:, None]
        np.testing.assert_allclose(out["delta"], expected, atol=1e-14, rtol=0)
        np.testing.assert_array_equal(out["rate"][0, 0], 1)

    def test_paired_intervals(self):
        # Primary and arm two have identical stream-level failures.
        self.hits[:, :, 0, :, :48] = False
        self.hits[:, :, 2, :, :48] = False
        self.hits[:, :, 1, :, 96:] = False
        out = self._both()
        draw = np.random.default_rng(867703).integers(128, size=(4096, 128))
        signed = (draw >= 96).mean(axis=1) - (draw < 48).mean(axis=1)
        ci = np.quantile(signed, [0.025, 0.975])
        np.testing.assert_array_equal(out["delta"][..., 0], -16 / 128)
        np.testing.assert_array_equal(out["interval"][..., 1, :], 0)
        np.testing.assert_array_equal(
            out["interval"][..., 0, :], np.broadcast_to(ci, (2, 2, 8, 2))
        )

    def test_repermutations(self):
        rng = np.random.default_rng(313)
        self.hits = rng.integers(2, size=self.hits.shape, dtype=bool)
        out = self._both()
        reordered = self.hits[:, [2, 0, 1], :, :, :, :, ::-1]
        other = grade(reordered[:, :, [0, 2, 1], ::-1], self.start, self.end)
        np.testing.assert_array_equal(other["rate"], out["rate"][:, ::-1, :, [0, 2, 1]])
        np.testing.assert_allclose(
            other["interval"], out["interval"][:, ::-1, :, ::-1], atol=1e-14
        )
        # Reordering streams also remaps the finite bootstrap draws.
        idx = rng.permutation(128)
        moved = grade(np.take(self.hits, idx, axis=4), self.start[idx], self.end[idx])
        for k in ("rate", "delta"):
            np.testing.assert_allclose(moved[k], out[k], atol=1e-14, rtol=0)

    def test_invalid_inputs(self):
        p, a, b = self.hits, self.start, self.end
        for fn in (grade, recount):
            for args in (
                (p[:, :, :1], a, b),
                (p[..., :7], a, b),
                (p.view(np.uint8), a, b),
                (p, a[:-1], b),
                (p, a.astype(float), b),
                (p, a - 1, b),
                (p, a + 1, b),
                (p, a, b - 1),
                (p, a, b + 1),
            ):
                with self.assertRaises(ValueError):
                    fn(*args)

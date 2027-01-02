"""Paired source calibration and delivery contrasts on synthetic streams."""

import unittest

import numpy as np
from rtm_repair_memodaymix_grade import ARMS, grade
from rtm_repair_memodaymix_recount import recount


class MixGrade(unittest.TestCase):
    def setUp(self):
        self.target = np.zeros(8192, dtype=int)
        self.choice = np.ones((2, 3, 8192, 36), dtype=np.int8)
        self.choice[..., 0] = 0
        self.pos = np.arange(8192) % 256
        self.age = self.pos % 16
        self.selected = self.pos < 64
        self.stale = self.pos < 32
        self.changed = self.pos < 20
        self.trust = (~self.stale).astype(float)
        self.fixed = np.full(8192, 0.5)

    def args(self):
        return (
            self.choice,
            self.target,
            self.age,
            self.selected,
            self.stale,
            self.changed,
            self.trust,
            self.fixed,
        )

    def test_selected_source_brier_and_strict_control_order(self):
        self.assertEqual(
            ARMS[0:8],
            tuple(
                "internal" + k
                for k in (
                    "Mix",
                    "Always",
                    "Two",
                    "Guard",
                    "Echo",
                    "Logit",
                    "Fixed",
                    "Hard",
                )
            ),
        )
        self.assertEqual(ARMS[33:], ("resetMix", "resetAlways", "resetTwo"))
        self.choice[0, :, :, [3, 23, 27, 32]] = 0
        self.choice[1, :, :, [5, 24, 33, 34, 35]] = 0
        self.trust[~self.selected] = -1
        self.fixed[~self.selected] = 1
        z = grade(*self.args())
        np.testing.assert_array_equal(
            z["sizes"], [8192, 1536, 6144, 384, 1024, 1024, 640]
        )
        np.testing.assert_array_equal(
            z["delta"][0, 0], [1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 0, 0, 0, 1]
        )
        np.testing.assert_array_equal(
            z["delta"][0, 1], [1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1]
        )
        np.testing.assert_array_equal(z["adaptive"], [False, True])
        np.testing.assert_array_equal(z["location"], [False, False])
        np.testing.assert_array_equal(z["intrinsic"], [False, False])
        np.testing.assert_array_equal(z["useful"], [True, True])
        np.testing.assert_array_equal(z["brier"], [0, 0.25])
        np.testing.assert_array_equal(z["brierInterval"], [0.25, 0.25])
        self.assertEqual(z["brierGain"].shape, ())
        self.assertEqual(z["calibrated"].shape, ())
        self.assertTrue(z["calibrated"])
        recount(*self.args(), z)

    def test_weak_effects_and_zero_lower_bound(self):
        # One order per quartet remains below the 0.5 percentage point gate.
        self.choice[0, :, self.pos > 0, 2] = 0
        # Concentrating all benefits in the first quartet makes the CI include zero.
        self.choice[1, :, 256:, 6] = 0
        self.fixed[:] = self.trust
        self.fixed[:256] = 1 - self.trust[:256]
        z = grade(*self.args())
        self.assertGreater(z["brierGain"], 0.01)
        self.assertEqual(z["brierInterval"][0], 0)
        self.assertFalse(z["calibrated"])
        self.assertGreater(z["delta"][0, 1, 5], 0.001)
        np.testing.assert_array_equal(z["adaptive"], [True, False])
        np.testing.assert_array_equal(z["useful"], [False, True])
        np.testing.assert_array_equal(z["location"], [True, True])
        np.testing.assert_array_equal(z["intrinsic"], [True, True])
        recount(*self.args(), z)

    def test_unequal_subsets_and_corruptions(self):
        rng = np.random.default_rng(5623)
        self.target[:] = rng.integers(4, size=8192)
        self.choice[:] = rng.integers(4, size=self.choice.shape)
        self.age = (np.arange(8192) % 64) % np.repeat(rng.integers(5, 45, size=128), 64)
        self.stale = self.selected & (rng.random(8192) < 0.53)
        self.changed = self.stale & (rng.random(8192) < 0.62)
        self.trust[:] = rng.random(8192)
        self.fixed[:] = rng.random(8192)
        z = grade(*self.args())
        recount(*self.args(), z)
        ix = np.flatnonzero(self.selected).reshape(32, 64)
        truth = 1.0 - self.stale[ix]
        diff = ((self.fixed[ix] - truth) ** 2 - (self.trust[ix] - truth) ** 2).mean(
            axis=1
        )
        draws = np.random.default_rng(850904).integers(32, size=(4096, 32))
        np.testing.assert_allclose(
            z["brierInterval"],
            np.quantile(diff[draws].mean(1), [0.025, 0.975]),
            rtol=0,
            atol=1e-14,
        )
        self.assertAlmostEqual(z["brierGain"], diff.mean(), places=14)
        for key in ("brierGain", "interval", "brierInterval", "delta", "adaptive"):
            observed = z[key]
            with self.assertRaises(AssertionError):
                recount(
                    *self.args(),
                    {
                        **z,
                        key: (
                            ~observed
                            if observed.dtype == np.bool_
                            else observed + 0.001
                        ),
                    },
                )

    def test_invalid_masks_codes_and_probabilities(self):
        args = self.args()
        for index, value in (
            (0, self.choice[..., :35]),
            (4, self.stale.astype(int)),
            (5, self.selected),
            (5, np.arange(8192) == 0),
            (6, np.full(8192, np.nan)),
            (7, np.full(8192, 1.01)),
        ):
            case = list(args)
            case[index] = value
            with self.assertRaises(ValueError):
                grade(*case)
            with self.assertRaises(ValueError):
                recount(*case, {})

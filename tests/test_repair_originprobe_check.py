"""Synthetic checks of the two displays' common and opposing directions."""

import unittest

import numpy as np
from rtm_repair_grounded_check import read as marker_read
from rtm_repair_originprobe_check import read


class OriginProbeCheck(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7329)
        route = np.repeat(list(np.ndindex(8, 2)), 8, axis=0)
        rng.shuffle(route)
        first = rng.choice([-1, 1], size=(16, 2))
        self.data = {
            "index": route,
            "order": np.array([4 * k + rng.permutation(4) for k in route @ [2, 1]]),
            "historyIndex": np.array(list(np.ndindex(8, 2, 2, 2))),
            "receipt": np.column_stack([first, -first]).ravel(),
            "beta": rng.normal(size=20) / 4,
            "gram": np.tile(np.eye(4), (16, 4, 1, 1)),
            "cross": rng.normal(size=(128, 4, 4)),
        }
        self.h = rng.normal(size=(128, 2, 5, 9)).astype(np.float32)
        self.axis = np.eye(9)[3]
        self.a = rng.normal(size=(128, 2, 9)).astype(np.float32)
        self.a[::2, :, 3] *= 0.015

    def test_signal_for_each_phase_and_display(self):
        old = marker_read(self.data, self.h, np.zeros(9))
        result = read(self.data, self.h, self.a, self.axis)
        for key in ("drop", "labels", "receipt", "part", "case"):
            np.testing.assert_array_equal(result[key], old[key])
        self.assertEqual(result["proj"].shape, (23, 128, 2, 1))
        proj = (
            50
            * self.a[..., 3].astype(float)
            / np.linalg.norm(self.a.astype(float), axis=-1)
        )
        common = (proj + proj[:, ::-1]) / 2
        for stage, base in enumerate(old["signal"]):
            np.testing.assert_allclose(
                result["proj"][stage, ..., 0], proj, rtol=0, atol=1e-12
            )
            adjustment = 0
            if 9 <= stage < 13 or stage >= 21:
                adjustment = common - proj
            elif 13 <= stage < 17:
                adjustment = -common
            elif 17 <= stage < 21:
                adjustment = proj - common
            expected = np.clip(base[..., 0] + adjustment, -1, 1)
            np.testing.assert_allclose(
                result["signal"][stage, ..., 0], expected, rtol=0, atol=1e-12
            )
        new = result["signal"][9:13]
        self.assertTrue((abs(new) == 1).any() and (abs(new) < 1).any())

    def test_swapping_displays_interchanges_correction_and_reversal(self):
        original = read(self.data, self.h, self.a, self.axis)
        reverse = read(self.data, self.h, self.a[:, ::-1], self.axis)
        for i, j in ((9, 17), (13, 13), (17, 9)):
            np.testing.assert_array_equal(
                original["signal"][i : i + 4], reverse["signal"][j : j + 4]
            )
        local = self.data["index"][:, 0] == 2
        signal = original["signal"]
        np.testing.assert_array_equal(signal[21, local], signal[10, local])
        np.testing.assert_array_equal(signal[21, ~local], signal[9, ~local])
        np.testing.assert_array_equal(signal[22], signal[9])

    def test_projection_invariant_to_positive_rescaling_and_target(self):
        self.axis = np.arange(9, dtype=float)
        self.axis /= np.linalg.norm(self.axis)
        result = read(self.data, self.h, self.a, self.axis)
        self.data["index"] = np.column_stack((self.data["index"], np.arange(128)))
        self.a[:, 0] *= 4
        self.a[:, 1] /= 2
        rescaled = read(self.data, self.h, self.a, self.axis)
        for key, value in result.items():
            np.testing.assert_array_equal(rescaled[key], value)

    def test_invalid_states_and_directions(self):
        for axis in (
            self.axis * 2,
            self.axis[:-1],
            self.axis.astype(np.float32),
            self.axis * np.nan,
        ):
            with self.assertRaises(ValueError):
                read(self.data, self.h, self.a, axis)
        for answer in (self.a[..., :-1], self.a.astype(float), self.a[:, :1]):
            with self.assertRaises(ValueError):
                read(self.data, self.h, answer, self.axis)
        for value in (0, np.nan, np.inf):
            self.a[1, 1] = value
            with self.assertRaises(ValueError):
                read(self.data, self.h, self.a, self.axis)

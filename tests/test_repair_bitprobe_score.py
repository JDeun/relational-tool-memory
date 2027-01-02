"""Check budget symmetry and the distinction between the two registered screens."""

import unittest

import numpy as np
import rtm_repair_bitprobe_world as world
from rtm_repair_bitprobe_decision import decide
from rtm_repair_bitprobe_paths import contrasts


class BitprobeScreen(unittest.TestCase):
    def test_shared_noise_and_known_ambiguities(self):
        v = {
            "part": np.array([[0.3, 0], [-0.3, 0], [0.6, 0], [-0.6, 0]]),
            "reverse": np.array([1, 0, 3, 2]),
        }
        w = world.simulate({"mass": np.full((2, 4), 0.25)}, v)
        d, b = np.moveaxis(w["bits"], -1, 0)
        paid = w["selected"] >= 0
        np.testing.assert_array_equal(d[1], d[4])
        np.testing.assert_array_equal(b[0], b[4])
        np.testing.assert_array_equal(d[0], paid & w["noise"])
        np.testing.assert_array_equal(b[0], d[0])
        self.assertTrue((b[1] != b[4]).any())
        self.assertFalse(w["bits"][:, ~paid].any())

    def test_disentangle_question_set_from_policy(self):
        state = np.array([0.80, 0.80])
        center = np.full((2, 3, 6), -0.001)
        center[:, :, 0] = 0.001
        band = np.stack([center - 0.0001, center + 0.0001])
        self.assertTrue(decide(state, center, band)["beatsAll"])
        band[0, 0, 2, 0] = 0
        verdict = decide(state, center, band)
        self.assertTrue(verdict["beatsDirection"])
        self.assertFalse(verdict["beatsAll"])
        center[1, 0, 2] = -0.002
        self.assertFalse(decide(state, center, band)["beatsDirection"])
        center[1, 0, 2] = 0.0
        state[1] = 0.79
        self.assertFalse(decide(state, center, band)["beatsDirection"])

    def test_paired_average(self):
        changed = np.zeros((2, 5, 5, 2, 32))
        changed[:, 4, 1] = 0.8
        changed[:, 4, 4] = 0.4
        changed[:, 4, 3] = 0.9
        changed[:, 2] = 0.5
        changed[:, 3] = 0.25
        level, metrics, d = contrasts({"full": changed + 0.01, "middle": changed})
        np.testing.assert_allclose(metrics[:, 4, 0], 0.6)
        np.testing.assert_allclose(level[:, 4, 0], 0.01)
        np.testing.assert_allclose(d[:, 1, 0], 0.1)
        np.testing.assert_allclose(d[:, 2, 0], 0.35)
        np.testing.assert_allclose(d[:, 0, 3], 0.9)

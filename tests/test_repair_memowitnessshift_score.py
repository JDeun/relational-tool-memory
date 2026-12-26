import unittest

import numpy as np
from rtm_repair_memowitnessshift_policy import report
from rtm_repair_memowitnessshift_score import evaluate
from rtm_repair_memowitnessshift_verify import verify


class Sensitivity(unittest.TestCase):
    def setUp(self):
        self.x = report()[1]
        self.y = {"groups": np.full((2, 16, 4, 8, 6), 0.6), "calls": np.ones((4, 6))}

    def test_already_failed(self):
        z = evaluate(self.x, self.y)
        np.testing.assert_array_equal(z["safeRadius"], 0)
        np.testing.assert_array_equal(z["passUniform"][2], [False, False, True])
        np.testing.assert_array_equal(z["radius"][2, :, 2], 1)

    def test_boundaries(self):
        self.y["calls"][:, 0] = 0.85
        self.y["groups"][:, :, :, 0, 0] -= 0.002
        z = evaluate(self.x, self.y)
        np.testing.assert_array_equal(z["safeRadius"][0], 1)
        verify(self.y, z)

    def test_interior(self):
        self.y["calls"][:, 0] = [1, 0.6, 0.6, 0.6]
        self.y["groups"][0, 0, :, 0, 0] -= 0.016
        z = evaluate(self.x, self.y)
        np.testing.assert_allclose(z["radius"][0, :, 2], [0.5, 1, 0.5])
        np.testing.assert_allclose(z["safeRadius"][0], [0.5, 1 / 15, 1 / 15])
        verify(self.y, z)

    def test_joint_only(self):
        self.y["calls"][:, 0] = 0.7
        self.y["groups"][1, :, :, 0, 0] += 0.01 * np.tile(
            [[-1, 1, 1, -1], [1, -1, -1, 1]], (8, 1)
        )
        z = evaluate(self.x, self.y)
        np.testing.assert_allclose(z["safeRadius"][0], [1, 1, 0.2])
        verify(self.y, z)

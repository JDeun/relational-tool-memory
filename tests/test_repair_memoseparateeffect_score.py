import unittest

import numpy as np
from rtm_repair_memoseparateeffect_score import split


class TestSplit(unittest.TestCase):
    def test_symmetric(self):
        v = np.array([[[0.2, 0.1, 0.05], [0.4, 0.2, 0], [0.0, 0.0, 0.0]]])
        info = split(v)
        np.testing.assert_allclose(info["stats"][..., 3], [[0.25, 0.5, 0]])
        np.testing.assert_allclose(info["terms"], [[-0.075, -0.075]])

    def test_loss(self):
        info = split(np.array([[0.2, 0.0, 0.2], [0.2, 0.1, 0.0]]))
        np.testing.assert_allclose(info["terms"], [0, -0.3])

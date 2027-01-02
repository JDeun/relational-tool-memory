"""Symmetry and conservation of the two-channel decomposition."""

import unittest

import numpy as np
from rtm_repair_memodayjointsplit_policy import read
from rtm_repair_memodayjointsplit_score import decompose


class Split(unittest.TestCase):
    def test_identity(self):
        rng = np.random.default_rng(9444)
        data = rng.normal(size=(2, 2, 5, 3, 2))
        parts = decompose(data)
        np.testing.assert_allclose(parts[:, :, 0], parts[:, :, 1:4].sum(2))
        np.testing.assert_allclose(parts[:, :, 4], parts[:, :, 2:4].sum(2))
        swapped = decompose(data[:, :, [0, 2, 1, 3, 4]])
        np.testing.assert_allclose(parts, swapped[:, :, [0, 1, 3, 2, 4]])

    def test_snapshot(self):
        self.assertTrue(read(9444)["reproduced"])
        s = read(9443)
        self.assertTrue(
            (s["ceiling"].mean((2, 3)) >= s["gain"][:, :, 4].max(1)[:, None] - 1e-9)[
                :, 0
            ].all()
        )

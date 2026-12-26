"""Check equal budgets, polar factor and intervention replay on the new grid."""

import unittest

import numpy as np
import rtm_repair_memodaydory_frame as fr


class AddressFrame(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.epoch = fr.load_inputs()
        cls.raw = fr.freeze(cls.epoch)

    def test_verify(self):
        self.assertTrue(fr.audit(self.raw, self.epoch)["reproduced"])

    def test_nearest_orthogonal_map(self):
        raw, orthogonal = self.raw["axes"]
        u, _, v = np.linalg.svd(raw)
        np.testing.assert_allclose(u @ v, orthogonal, atol=1e-14)
        with self.assertRaises(ValueError):
            fr.polar(raw[:, ::-1])

    def test_initial_norm_and_signs_both_frames(self):
        x = self.raw
        s = fr.initialize(x["rows"], x["axes"])
        norm = np.linalg.norm(s, axis=(2, 3))
        np.testing.assert_allclose(norm[0], norm[1], rtol=1e-15, atol=1e-15)
        signs = (x["axes"] @ s)[..., 0] > 0
        for output in signs:
            np.testing.assert_array_equal(output, x["rows"][:, :2] > 0)

    def test_invalid_revision(self):
        stages = self.raw["stages"].copy()
        stages[2, 14] *= -1
        with self.assertRaises(AssertionError):
            fr.audit({**self.raw, "stages": stages}, self.epoch)

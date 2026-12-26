import unittest

import numpy as np
import rtm_repair_livereuse_score as s


class Reuse(unittest.TestCase):
    def setUp(self):
        self.idx = s.io.load(s.src.prev.DEST, s.PINS[7081])["index"]
        self.obs = s.io.load(s.src.DEST, s.PINS[7093])
        self.choice = np.zeros((2, 4, 15, 256), dtype=np.int8)
        self.first = self.obs["rows"][:, :2].ravel()
        self.rest = self.obs["rows"][:, 2:].ravel()

    def test_no_signal(self):
        r, m = s.evaluate(self.obs, self.choice, self.idx)
        np.testing.assert_allclose(r[..., self.rest], 0.5)
        np.testing.assert_allclose(r[:, 0, ..., self.first], 1)
        np.testing.assert_allclose(r[:, 4, ..., self.first], 0, atol=1e-12)
        np.testing.assert_allclose(m.sum(-1), 1)
        np.testing.assert_allclose(m[:, :, :, 2, :, :, 1], 1)

    def test_feedback(self):
        c = self.choice
        c[:, :, 9] = 1 - 2 * self.idx[:, 2]
        r, m = s.evaluate(self.obs, c, self.idx)
        np.testing.assert_allclose(r[:, 0, :, :, 9][..., self.rest], 1)
        np.testing.assert_allclose(r[:, 4, :, :, 9][..., self.rest], 0, atol=1e-12)
        np.testing.assert_allclose(m[:, :, 0, :, :, 9, 0], 0.14)
        c[..., self.rest] *= -1
        second, new = s.evaluate(self.obs, c, self.idx)
        np.testing.assert_array_equal(m, new)
        np.testing.assert_array_equal(second[..., self.first], r[..., self.first])

    def test_bypass(self):
        c = self.choice
        c[:, :, 3] = 1 - 2 * self.idx[:, 2]
        r, _ = s.evaluate(self.obs, c, self.idx)
        np.testing.assert_allclose(r[:, :, 2, :, 9][..., self.rest], 0.86)
        np.testing.assert_allclose(r[:, :, 0, :, 9][..., self.rest], 0.5)
        with self.assertRaises(ValueError):
            s.evaluate(self.obs, c[:, :, :14], self.idx)

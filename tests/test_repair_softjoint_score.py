import unittest

import numpy as np
import rtm_repair_softjoint_score as score


class Contrast(unittest.TestCase):
    def test_gaps(self):
        z = np.zeros((3, 25))
        z[:, 23] = [0.1, 0.2, 0.7]
        z[:, 24] = [0.2, 0.3, 0.5]
        z[:, 1] = [0.6, 0.1, 0.2]
        z[:, 2] = [0.1, 0.1, 0.4]
        np.testing.assert_allclose(
            score.contrasts(z), [0.6, 0.5, 0.7, 0.2, 0.1, 0.3, 0.2]
        )

    def test_gate(self):
        idx = np.array(list(np.ndindex(8, 2, 8)))
        idx[:, 2] %= 2
        d = np.zeros((2, 4, 2, 2, 2, 3, 25, 128), np.int8)
        d[..., 2, 23, :] = 1 - 2 * idx[:, 2]
        r = score.evaluate(d, idx, np.array([True, False]))
        np.testing.assert_allclose(r["delta"], 0.5)
        np.testing.assert_allclose(r["leave"], 0.5)
        self.assertTrue(r["accepted"][0].all())
        self.assertFalse(r["both"].any())

    def test_asymmetric_copy(self):
        idx = np.array(list(np.ndindex(8, 2, 8)))
        idx[:, 2] %= 2
        d = np.zeros((2, 4, 2, 2, 2, 3, 25, 128), np.int8)
        d[:, :, :, 1, 0] = 1 - 2 * idx[:, 2]
        r = score.evaluate(d, idx, np.array([True, True]))
        np.testing.assert_allclose(
            r["mean"][0, :, 0, 0, 0], [0.58, 0.56, 0.54, 0.52, 0.5]
        )

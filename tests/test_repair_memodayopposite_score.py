import unittest

import numpy as np
from rtm_repair_memodayopposite_score import contrast_test, phases, replay


class StreamTest(unittest.TestCase):
    def test_offer_replay(self):
        pair = np.arange(64) % 8
        f = np.repeat(np.stack((pair, (pair + 1) % 8), axis=1)[:, None], 4, axis=1)
        native = np.zeros((64, 9, 4), int)
        both = f.transpose(0, 2, 1)
        native[:, 1:3] = both
        native[:, 3:5] = both
        truth = np.random.default_rng(1).integers(2, size=(64, 128, 8))
        chosen = np.stack([truth] * 6)
        mass = np.zeros_like(chosen)
        mass[1] = 1
        chosen[2] = 1 - truth
        r = replay(f, chosen, mass, truth, native, both, both)
        np.testing.assert_array_equal(r[:2, :2], 4096)
        np.testing.assert_array_equal(r[:2, 2], 0)

    def test_recovery_boundaries(self):
        regimes = np.tile(np.repeat([3, 1, 2, 0], 32), (64, 1))
        x = np.zeros((6, 64, 128, 8), bool)
        x[:, :, 32:40] = True
        x[:, :, 64:72] = True
        y = phases(x, regimes)
        np.testing.assert_array_equal(y["recovery"][:, 0], 4096)
        np.testing.assert_array_equal(y["recovery"][:, 1], 0)
        self.assertEqual(y["recoveryN"], 4096)

    def test_harm_blocks_selection(self):
        src = np.full((6, 64), 500)
        src[4] = 650
        read = np.zeros((2, 3, 6, 64), int)
        r = np.zeros((6, 2), int)
        r[3, 0] = 3
        self.assertFalse(contrast_test(src, read, r, 100)["sourcePass"])
        r[3, 0] = 2
        self.assertTrue(contrast_test(src, read, r, 100)["sourcePass"])

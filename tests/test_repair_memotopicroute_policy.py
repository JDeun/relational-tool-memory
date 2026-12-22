import unittest

import numpy as np
from rtm_repair_memotopicroute_policy import freeze


def sample():
    keys = np.tile([1, 1, 1, 0, 0, 0, 1, 0], (256, 1))
    raw = [
        {
            "slot_router": -np.ones(6),
            "external_router": np.zeros(6),
            "scale": np.ones(6, np.float32),
        }
    ] * 2
    sim = np.zeros((2, 512, 2, 6), np.float32)
    sim[:, 256:, 0] = 1
    return keys, raw, {"sim": sim, "pred": np.zeros((2, 256, 8, 2), int)}


class TestRouteReplay(unittest.TestCase):
    def test_reversal(self):
        keys, r, y = sample()
        a = freeze(keys, r, y)["action"]
        np.testing.assert_array_equal(a[0, 0, :, 1], [7, 6, 6])
        keys[:, 4:] = keys[:, [6, 7, 4, 5]]
        y["sim"] = y["sim"][:, :, ::-1]
        np.testing.assert_array_equal(a, freeze(keys, r, y)["action"])

    def test_obvious(self):
        keys, r, y = sample()
        keys[:, 2] = 0
        a = freeze(keys, r, y)["action"]
        np.testing.assert_array_equal(a[..., 0], 1)
        np.testing.assert_array_equal(a[..., 1], 8)
        r[0]["scale"][0] = 0
        with self.assertRaises(ValueError):
            freeze(keys, r, y)

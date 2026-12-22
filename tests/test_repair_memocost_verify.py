import unittest

import numpy as np
import rtm_repair_memocost_verify as v


def trial():
    z = {
        "requested": np.ones((2, 32, 2, 2)),
        "function": np.ones((2, 32, 2, 2)),
        "gates": np.ones((2, 32, 2, 2, 2, 5), bool),
        "votes": np.zeros((2, 32, 2, 2, 2, 2, 2, 16), int),
    }
    r = {
        "logits": np.zeros((32, 5, 2, 2)),
        "scores": np.zeros((32, 6, 7)),
        "votes": np.zeros((32, 6, 7), int),
        "reads": np.ones((32, 6, 7), int),
        "seconds": np.ones((32, 6)),
        "readSeconds": np.ones((32, 5, 7)),
        "tokens": np.ones((32, 5, 2), int),
    }
    r["reads"][:, :, 1] = 0
    return z, r


class CostTest(unittest.TestCase):
    def test_components(self):
        z, r = trial()
        x = v.verify(z, 1, r)
        self.assertTrue(x["allEqual"])
        self.assertTrue((x["totalMeanMs"] == 5000).all())
        self.assertTrue((x["totalTokens"] == [192, 64, 128, 192]).all())
        self.assertTrue(
            (x["minimalMeanMs"] == [5000, 2000, 2000, 5000, 5000, 5000, 5000]).all()
        )

    def test_blocked(self):
        z, r = trial()
        r["logits"][0, 1, 0, 1] = 1
        with self.assertRaises(ValueError):
            v.verify(z, 0, r)
        r["reads"][0] = [0, 0, 1, 0, 0, 0, 0]
        t = v.verify(z, 0, r)
        self.assertFalse(t["allEqual"])
        np.testing.assert_array_equal(t["sourceChange"], [1, 0, 1])
        r["votes"][0, :, 0] = r["scores"][0, :, 0] = 1
        with self.assertRaises(ValueError):
            v.verify(z, 0, r)

    def test_change(self):
        z, r = trial()
        r["votes"][0, :, 2] = r["scores"][0, :, 2] = -1
        self.assertEqual(v.verify(z, 0, r)["votedChange"][2], 1)
        r["votes"][0, 0, 2] = 1
        with self.assertRaises(ValueError):
            v.verify(z, 0, r)

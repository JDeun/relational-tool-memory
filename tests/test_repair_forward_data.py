import unittest

import numpy as np
import rtm_repair_forward_data as f


class Forward(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.d = f.report()

    def test_disjoint(self):
        d = self.d
        x = np.concatenate(
            [
                d["anchor"][:, :, 0].flatten(),
                d["probes"].flatten(),
                d["historyExample"].reshape(16, 4, 2)[:, :2, 0].flatten(),
                d["ticket"][:, 0],
            ]
        )
        self.assertEqual(len(set(x)), len(x))
        np.testing.assert_array_equal(d["truth"][0], 1 - 2 * d["index"][:, 2])
        np.testing.assert_array_equal(d["truth"][1], -d["truth"][0])
        for g, l in np.ndindex(8, 2):
            sel = np.all(d["index"][:, :2] == (g, l), axis=1)
            self.assertEqual(sel.sum(), 8)
            self.assertEqual(d["truth"][0, sel].sum(), 0)

    def test_paired(self):
        d = self.d
        for row in d["score"][[1, 4]]:
            np.testing.assert_array_equal(row, d["score"][0])
        self.assertEqual(d["mass"].shape, (7, 128, 4, 2))
        np.testing.assert_array_equal(d["observed"][:, 0, 0], d["observed"][:, 0, 1])
        self.assertTrue(np.all(d["collision"][:, 0] == d["counts"] ** 2))

    def test_blind(self):
        d = self.d
        rules, a = f.plan(d["anchor"], d["probes"])
        obs = d["observed"][:, :, ::-1]
        change = f.infer(
            rules,
            a,
            obs,
            d["historyExample"],
            d["ticket"][:, [0, 2, 1]],
            d["index"][:, :2],
            d["receipt"],
        )
        np.testing.assert_array_equal(
            change["mass"], d["mass"][[0, 4, 5, 6, 1, 2, 3], :, :, ::-1]
        )
        np.testing.assert_array_equal(
            change["score"], -d["score"][[0, 4, 5, 6, 1, 2, 3]]
        )

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            f.votes([], [], [], probe="x")

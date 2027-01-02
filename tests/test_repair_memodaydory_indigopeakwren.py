import unittest

import numpy as np
import rtm_repair_memodaydory_indigopeakwren as a


class Cross(unittest.TestCase):
    def test_columns(self):
        req = {"past": np.array([1, 0, 1]), "similar": np.array([0, 0, 1])}
        reader = {"past": 0, "similar": 1}

        def check(r, q):
            return np.repeat(
                np.array([q[0] == r, True, r == 1])[:, None, None], 2, axis=-1
            )

        z = a.compare(req, reader, check, np.array([1, 0, 2]))
        self.assertEqual(
            z,
            [
                [1, 0, 0, 0, 0, 0, 0, 0],
                [1, 1, 0, 0, 1, 1, 0, -2],
                [1, 0, 1, 0, 0, 1, 1, 0],
                [0] * 8,
            ],
        )
        with self.assertRaises(AssertionError):
            a.compare(req, reader, check, np.array([1, 0, 0]))

    def test_binary(self):
        v = a.binary()
        self.assertEqual(v["0"]["accuracy"][1], "45/64")
        self.assertEqual(v["1"]["accuracy"][1], "5/8")
        for k in v:
            self.assertEqual(v[k]["accuracy"][3], "2/3")
            self.assertEqual(v[k]["positive"][:4], v["0"]["positive"][:4])
        self.assertEqual(v["7/15"]["positive"][4], "1/2")
        self.assertEqual(v["0"]["positive"][4], "25/43")
        self.assertEqual(v["1"]["positive"][4], "5/11")

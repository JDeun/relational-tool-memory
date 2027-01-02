import unittest

import numpy as np
import rtm_repair_routelimit_score as s
from test_repair_writevalue_score import fixture


class Limits(unittest.TestCase):
    def test_random_witnesses(self):
        from rtm_repair_routelimit_verify import verify

        index, bank, grid, state, _, mass = fixture()
        args = bank, grid, state, mass
        f = s.p.freeze(index[:, :2], *args)
        result = s.evaluate(index[:, 2], f)
        check = verify((index, *args), result)
        self.assertTrue((check["lower"] <= check["upper"] + 1e-12).all())
        self.assertTrue(
            (check["lower"] <= check["oracle"] - check["static"] + 1e-12).all()
        )

    def test_always_identical(self):
        a = np.full((512, 3, 82), 2, np.int8)
        r = s.bounds(a[:, 0], a, np.full(512, 1 / 512))
        self.assertEqual(r["upper"], 0)
        self.assertEqual(r["lower"], 0)
        self.assertEqual(r["oracle"], 1)
        self.assertEqual(r["opponents"][0], 1025)

    def test_obvious_win(self):
        a = np.zeros((512, 3, 82), np.int8)
        a[:, 2, 0] = 2
        r = s.bounds(a[:, 0], a, np.full(512, 1 / 512))
        self.assertEqual(r["upper"], 1)
        self.assertEqual(r["lower"], 1)

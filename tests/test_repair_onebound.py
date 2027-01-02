import unittest

import numpy as np
import rtm_repair_onebound_score as s
from test_repair_writevalue_score import fixture


class CaseBound(unittest.TestCase):
    def test_matching_and_recount(self):
        from rtm_repair_onebound_check import audit

        idx, bank, grid, state, _, mass = fixture()
        params = bank, grid, state, mass
        diff, w = s.p.contrast(idx[:, :2], *params)
        actual = s.evaluate(*(np.stack([x] * 3) for x in (diff, w, idx[:, 2])))
        for k, v in audit(idx, *params).items():
            np.testing.assert_allclose(actual[k][0], v, rtol=0, atol=1e-12)

    def test_off_equal(self):
        d = np.zeros((3, 2, 4, 128, 3))
        w = np.ones((3, 4, 128)) / 512
        side = np.zeros((3, 128))
        d[..., 1] = 2
        np.testing.assert_array_equal(s.evaluate(d, w, side)["upper"], np.ones((3, 2)))
        d[..., 0] = 1
        with self.assertRaises(ValueError):
            s.evaluate(d, w, side)

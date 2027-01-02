import unittest

import numpy as np
import rtm_repair_memosingle_score as p
from test_repair_memoprobe_score import fixture


class TestOne(unittest.TestCase):
    def test_full(self):
        x = fixture()
        z = {"useful": np.ones_like(x["pick"]), "weights": [1.0, 0.5]}
        x["actions"][..., 3] = np.array([1, -1] * 4)[:, None, None]
        x["actions"][..., 4] = np.array([1, -1] * 4)[:, None]
        x["margin"][:] = [1, -1] * 4
        y = p.evaluate(x, z)
        np.testing.assert_array_equal(
            y["byCause"][:, :, [0, 2, 3, 5, 6, 7, 8, 9, 10]], 1.0
        )
        np.testing.assert_array_equal(y["detect"], [0, 0.5, 1])
        self.assertFalse(y["passed"].all())

    def test_control(self):
        x = fixture()
        x["pick"][:] = 0
        x["actions"][..., 3] = np.array([1, -1] * 4)[:, None, None]
        y = p.evaluate(x, {"useful": np.full_like(x["pick"], 2), "weights": [1.0, 0.5]})
        np.testing.assert_array_equal(y["expected"][:, [0, 2, 3]], [[1, 0.75, 0.5]] * 2)
        self.assertEqual(y["p"].shape, (2, 10))

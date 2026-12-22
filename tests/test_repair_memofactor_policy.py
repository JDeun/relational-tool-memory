import unittest

import numpy as np
import rtm_repair_memofactor_policy as p


class TestChoices(unittest.TestCase):
    def test_only_here(self):
        r = {
            "off": np.zeros((1024, 2)),
            "logits": np.zeros((4, 19, 1024, 2)),
            "sideLogit": np.zeros((4, 2, 1024, 2)),
        }
        r["logits"][0, :3, 0, 0] = [10, 3, 5]
        r["logits"][0, 6:9, 0, 0] = [0, -1, 7]
        r["off"][0, 0] = 2.0
        z = np.zeros((512, 4))
        v = p.assemble(r, z, z)
        np.testing.assert_array_equal(v[:, :1, 0][0], 4)
        np.testing.assert_array_equal(
            v[0, 0, [1, 2, 3, 13, 14, 15, 16]], [10, 8, 4, -4, 0, -2, 2]
        )
        np.testing.assert_array_equal(v[:, 1:], 0.0)

    def test_direct(self):
        r = {
            "off": np.zeros((1024, 2)),
            "logits": np.zeros((4, 19, 1024, 2)),
            "sideLogit": np.ones((4, 2, 1024, 2)),
        }
        z = np.ones((512, 4))
        v = p.assemble(r, z, -z)
        np.testing.assert_array_equal(v[1, :2, 9:11], [[1, -1], [-1, 1]])
        np.testing.assert_allclose(
            v[0, :2, 11], [np.tanh(0.5) ** 2, -(np.tanh(0.5) ** 2)]
        )
        np.testing.assert_array_equal(v[..., 11], v[..., 19])
        with self.assertRaises(ValueError):
            p.policy({}, [], [])

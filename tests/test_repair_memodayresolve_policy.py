import unittest

import numpy as np
from rtm_repair_memodayresolve_policy import choose
from rtm_repair_memodayresolve_score import compare


class Resolve(unittest.TestCase):
    def test_groups(self):
        old = np.ones((2, 32), np.int8)
        shape = (2, 2, 2, 4)
        site = np.broadcast_to([0, 1, 2, 3, 4, 2, 3, 4], (*shape, 8))
        replies = np.broadcast_to([1, -1, 1, -1, -1, 1, 1, -1], site.shape)
        p = np.full((*shape, 32), 0.5)
        p[..., 0] = 0.49
        p[..., 1] = 0.51
        result = choose(old, site, replies, p)
        np.testing.assert_array_equal(
            result["groups"][0, 0, 0, 0, :6], [1, 2, 3, 4, 5, 0]
        )
        np.testing.assert_array_equal(result["ticks"][0, 0, 0, 0, 0, :3], [8, 0, 4])
        np.testing.assert_array_equal(
            result["ticks"][4, 0, 0, 0, 0, :6], [8, 0, 8, 8, 0, 8]
        )
        with self.assertRaises(ValueError):
            choose(old, site * 0, replies, p)
        scores = np.broadcast_to(np.arange(-4, 5)[:, None, None], (2, 5, 9, 16, 16))
        r = compare(
            scores,
            np.ones((16, 16, 2)),
            np.ones((2, 2, 32)),
            result["ticks"],
            result["groups"],
            np.ones(2, bool),
        )
        np.testing.assert_array_equal(r["mean"][0, 0, 0], [16, 0, 512, 0, 480])
        self.assertTrue(r["restored"])

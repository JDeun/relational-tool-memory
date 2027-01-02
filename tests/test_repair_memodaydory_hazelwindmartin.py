import unittest

import numpy as np
import rtm_repair_memodaydory_hazelwindmartin as t


class Affine(unittest.TestCase):
    def test_line(self):
        arr = np.arange(8).reshape(2, 4)
        line = (arr, arr + 1)
        np.testing.assert_array_equal(t.apply(line, -1) + t.apply(line, 1), 2 * arr)

    def test_restore(self):
        w = t.g.job(175356001, 0, 24).observe()
        views = list(t.revisions(w))
        np.testing.assert_array_equal(views[0].z.old, views[2].z.old)
        np.testing.assert_array_equal(
            w.z.old, -views[1].z.old * np.array([[-1], [-1], [1], [-1]])
        )

    def test_trial(self):
        model = t.c.fit(175356002)
        for k in range(8):
            t.trial(175356101 + k, k, model, 64)

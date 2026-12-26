import unittest

import numpy as np
import rtm_repair_memotransfer_policy as p


def example():
    events = np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]])
    return np.broadcast_to(events[None, :, None, None, :], (2, 4, 64, 2, 3)).copy()


class TestSource(unittest.TestCase):
    def test_margins(self):
        for q in [0, 0.2, 0.5, 1.0]:
            w = p.weigh(q)
            np.testing.assert_allclose(w.sum(1), [0.57, 0.195, 0.195, 0.04])
            np.testing.assert_allclose(w.T, w)
        with self.assertRaises(ValueError):
            p.weigh(-1.0)

    def test_only_double(self):
        z = p.decisions(example())
        self.assertEqual(np.count_nonzero(z["score"]), 4)
        np.testing.assert_array_equal(z["checkLeft"] + z["checkLeft"].T, 1)
        np.testing.assert_array_equal(z["score"][1:3, 1:3], [[1, -1], [-1, 1]])
        np.testing.assert_allclose(z["history"].sum(-1), 1)
        np.testing.assert_allclose(z["history"][0], z["history"][2, ::-1])

    def test_mismatched(self):
        v = example()
        v[0, 0, 0, 0, 1] = 1
        with self.assertRaises(AssertionError):
            p.decisions(v)

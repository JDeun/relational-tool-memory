import unittest

import numpy as np
import rtm_lib_net as net
from rtm_lib_rank import fit
from rtm_lib_trial import TRAIN, Reader, forecast, groups_of, raw_scores


class Prospective(unittest.TestCase):
    def setUp(self):
        self.state = fit(
            {
                "One": [frozenset("abcd"), frozenset("cdef")],
                "Two": [frozenset("ef"), frozenset("fg")],
            }
        )
        self.w = {
            k: net._init(510109901, "inside" if k == "current" else k) for k in TRAIN
        }

    def test_disclosure(self):
        read = Reader(self.state)
        _, mem, valid, _ = read.add(frozenset("az"))
        self.assertEqual(valid.sum(), 6)
        _, repeat, _, _ = read.add(frozenset("az"))
        np.testing.assert_array_equal(mem, repeat)
        _, changed, now, _ = read.add(frozenset("c"))
        self.assertEqual(now.sum(), 5)
        np.testing.assert_array_equal(mem[:, 2], changed[:, 1])
        self.assertFalse(now[self.state.index["a"]])

    def test_future_independence(self):
        prefix = [frozenset("a"), frozenset("ac"), frozenset("a")]
        a = list(forecast(self.w, self.state, prefix + [frozenset("d")], True))
        b = list(forecast(self.w, self.state, prefix + [frozenset("f")], True))
        for x, y in zip(a[:3], b[:3], strict=True):
            self.assertEqual(x[2], y[2])
            for k in x[1]:
                np.testing.assert_array_equal(x[1][k], y[1][k])

    def test_restore(self):
        x, r, *_ = Reader(self.state).add(frozenset("e"))
        r[:, 1] = r[:, 2]
        saved = r.copy()
        s, err = raw_scores(self.w, x[None], r[None], True)
        np.testing.assert_array_equal(r, saved)
        self.assertLess(err, 1e-8)
        self.assertFalse(np.array_equal(s["inside"], s["bad"]))

    def test_ties(self):
        np.testing.assert_array_equal(
            groups_of([3.0, 1.0, 1.0 + 1e-10, 7.0, 0.0]), [2, 1, 1, 3, 0]
        )

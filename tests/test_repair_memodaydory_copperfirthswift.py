import unittest

import numpy as np
import rtm_repair_memodaydory_copperfirthswift as t


class TestExceptions(unittest.TestCase):
    def test_same_rule(self):
        r = np.eye(3).ravel() / 3
        g = np.random.default_rng(153656001)
        L = g.random((8, 128, 9))
        tags = g.random((9, 128)) < 0.5
        w = np.array([0.3, 0.5, 0.2])
        old, _ = t.recurrent(L, tags, r, w, 0.0)
        for eps in t.EPS:
            result, _ = t.recurrent(L, tags, r, w, eps)
            np.testing.assert_allclose(result, old)

    def test_relabel(self):
        r = t.d.OLD.ravel()
        g = np.random.default_rng(153656002)
        L = g.random((8, 128, 9))
        tags = g.random((9, 128)) < 0.5
        w = np.array([0.4, 0.3, 0.3])
        for eps in (0.0, 0.13, 0.5):
            a, _ = t.recurrent(L, tags, r, w, eps)
            b, _ = t.recurrent(L, tags, r, w, 1 - eps)
            c, _ = t.recurrent(L, ~tags, r, w, eps)
            np.testing.assert_allclose(a, b)
            np.testing.assert_allclose(a, c)

    def test_not_fresh(self):
        r = t.d.OLD.ravel()
        tag = np.zeros((3, 1), bool)
        L = np.ones((2, 1, 9))
        L[:, :, 0] = 5
        a, _ = t.recurrent(L, tag, r, np.array([0, 1.0, 0]), 0.5)
        self.assertGreater(a[0, 0], r[0])

    def test_zero(self):
        g = np.random.default_rng(153656003)
        r = t.d.OLD.ravel()
        l = g.random((8, 42, 9))
        tag = g.random((9, 42)) < 0.5
        w = np.array([0.4, 0.4, 0.2])
        a, _ = t.recurrent(l, tag, r, w, 0.0)
        b, _ = t.x.recurrent(l, tag, r, w)
        np.testing.assert_allclose(a, b)

    def test_trial(self):
        model, _, _ = t.fit(153656004, n=128)
        for k in t.m.CASES:
            r = t.trial(153656100 + k, k, model, n=48)
            self.assertAlmostEqual(sum(r["posterior"]), 1.0)

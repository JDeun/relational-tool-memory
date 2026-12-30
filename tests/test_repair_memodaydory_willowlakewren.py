import unittest

import numpy as np
import rtm_repair_memodaydory_willowlakewren as d


class Matched(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = 225566001
        cls.t = d.c.fit(cls.s + 50)
        cls.coef = d.tune(cls.s, cls.t, "four")

    def test_schedule(self):
        self.assertEqual(len(set(d.schedule())), 60)
        self.assertEqual({t[-1] for t in d.schedule()}, {4})

    def test_replay(self):
        for k in (0, 3, 6, 7):
            v = d.REUSE.copy()
            d.trial(self.s + 100 * k, k, (self.t, self.coef), 16)
            n, m, r, u, _check, _ret = d.REUSE - v
            self.assertEqual((n, m, r + u), (5, 15, 15))

    def test_read_cost(self):
        case = d.trace_review(self.s, 0)
        self.assertEqual(set(case), set(d.MODES))
        self.assertEqual([case[k][4] for k in d.MODES], [64] * 4)
        for line in case.values():
            self.assertLessEqual(sum(line[:3]), line[3])

    def test_projection(self):
        rows = d.trace_pairs(225566010)
        self.assertEqual(len(rows), 8)
        for count, picked, t0, t1 in rows:
            self.assertEqual(count, 512)
            self.assertLessEqual(picked, count)
            self.assertEqual((len(t0), len(t1)), (6, 6))
            self.assertGreater(min(t0 + t1), 0)

    def test_anchor(self):
        lock = np.array([False, False, True, True])
        p = np.array([0.5, 0.6, 0.3, 0.2])
        m = np.array([0.25, 0.3, -0.4, -0.4])
        gap = np.array([0.3, 0.2, 0.0, 0.0])
        take = d.guaranteed(lock, m, lock, p, gap, 0.02, 0.02)
        self.assertTrue(take.all())
        high = d.guaranteed(lock, m, lock, p, gap, 0.02, 0.1)
        self.assertEqual(high.tolist(), [False, True])

    def test_changes(self):
        x = np.zeros(4)
        y = np.asarray([-0.15, 0.0, 0.2, -0.05])
        self.assertEqual(d.distance(x, x, 16), 0.0)
        self.assertGreaterEqual(d.distance(x, y, 16), 0.2)
        self.assertEqual(d.distance(x, y, 16), d.distance(y, x, 16))
        self.assertEqual(d.allowance((1, (x, y, x)), (1, (x, y, x)), 16), (0, 0, 0, 0))
        self.assertGreater(d.allowance((1, (x, y, x)), (2, (x, y, x)), 16)[2], 0.0)

    def test_columns(self):
        R = np.arange(1.0, 61.0).reshape(2, 6, 5)
        R /= R.sum(-1, keepdims=True)
        F = R[..., :2] > 0.15
        fit = (
            1,
            np.array(
                [[0.2, 0.4, 0.1, -0.2], [0.4, -0.2, 0.3, -0.1], [-0.1, 0.1, 0.2, 0.1]]
            ),
        )
        z = np.linspace(-1, 1, 12)
        S, t = d.views(R, F, z, fit)
        ids = np.array([[2, 4, 2], [1, 2, 4]])
        (Q, r), m = d.selected_views(R, F, z, fit, ids)
        for a, b in zip((S, *t), (Q, *r), strict=True):
            np.testing.assert_allclose(a[:, ids], b[:, m[ids]], atol=2e-12, rtol=0.0)

    def test_chunks(self):
        with d.patch.object(d.gate.base, "table", d.probe_model.w.c.isolated.first):
            for k, (est, theta) in enumerate(self.coef[0]):
                self.assertEqual(
                    theta, d.gate.train(self.s + 100 * k, k, self.t, np.asarray(est))
                )

    def test_shared(self):
        for size in ("fine", "four", "wide"):
            d.compare_training(self.s, d.fit_shared(self.s, size))

    def test_useful(self):
        for width, last in zip((18, 30, 50, 70), (3, 6, 10, 15), strict=True):
            self.assertTrue(d.useful(width, last))
            self.assertFalse(d.useful(width, last + 1))
            self.assertFalse(d.useful(width, 0))

    def test_history(self):
        m = d.c.e.a.c.t.m
        for n in (257, 32768):
            rng = np.random.default_rng(225566002 + n % 2)
            states = m.switched(rng, n, 0.06, 16)
            from copy import deepcopy

            other = deepcopy(rng)
            native = m.Archive(rng, states[:-1], 6, d.c.e.a.c.v.MODELS)
            compact = object.__new__(m.Archive)
            d.slim(compact, other, states[:-1], 6, d.c.e.a.c.v.MODELS)
            for k in ("_copy", "_truth", "_other"):
                np.testing.assert_array_equal(getattr(native, k), getattr(compact, k))
            for kind in (True, False):
                np.testing.assert_array_equal(native.ask(kind), compact.ask(kind))
            self.assertEqual(native.calls, compact.calls)
            self.assertEqual(rng.bit_generator.state, other.bit_generator.state)

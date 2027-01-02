import unittest

import numpy as np
import rtm_repair_memodaydory_riverbaythrush as m


class TestStream(unittest.TestCase):
    def test_laws(self):
        for k in m.CASES:
            d = m.schedule(np.random.default_rng(2), 128, k)
            self.assertEqual(d.shape, (9, 128, 2))
            if k in (5, 6, 9):
                start = {5: 5, 6: 8, 9: 6}[k]
                np.testing.assert_array_equal(d[start], d[start - 1, :, ::-1])
            if k == 7:
                np.testing.assert_array_equal(d[-1], d[0])
                self.assertTrue(np.all(d[-2] == 0.5))

    def test_grid(self):
        r = np.full(9, 1 / 9)
        l = np.ones((9, 2, 9))
        l[:, :, 0] = 9
        self.assertEqual(m.estimate(r, l)[0], 0.0)
        l[1::2] = l[1::2, :, ::-1]
        self.assertEqual(m.estimate(r, l)[0], 0.0)
        l[l == 9] = 1000
        self.assertGreater(m.estimate(r, l)[0], 0.0)

    def test_shape(self):
        p = m.b.Params()
        plan = m.e.build(p)
        R = m.d.OLD
        stream = m.sessions(152346001, 40, 7)
        raw, idx = m.history(stream, plan)
        v = m.e.moments(plan, idx[0])
        for x, y in zip(m.normalize(v, R), m.d.normalize(v, R)):
            np.testing.assert_allclose(x, y)
        self.assertEqual(raw.shape, (8, 6, 40))
        priors = m.priors(plan, idx, R, 1.0)
        np.testing.assert_allclose(priors["memory"], np.tile(R.ravel(), (40, 1)))
        np.testing.assert_allclose(
            priors["independent"], np.tile(priors["product"], (40, 1, 1))
        )

    def test_trial(self):
        p, w = m.b.train(152346002)
        model = m.Model(p, w, m.e.build(p), m.d.OLD, 0.2)
        row = m.trial(152346003, 6, model, 48)
        self.assertEqual(
            row["scores"]["memory"]["hits"], row["scores"]["direct"]["hits"]
        )

import unittest

import numpy as np
import rtm_repair_memodaydory_brighthavenwren as c


class Switch(unittest.TestCase):
    def test_ridge(self):
        X = np.array([[1.0, -1], [1, 0], [1, 1]])
        np.testing.assert_allclose(c.coeff(X, X[:, 1]), [0, 2 / 3])

    def test_run(self):
        s = 222356001
        par = c.train(s)
        row = c.trial(s, 0, c.core.a.c.fit(s + 50), c.core.sensor.learn(s), par, 64)
        self.assertEqual(len(row["info"]["unseen"]), 76)
        self.assertEqual(row["scores"]["protected"], row["scores"]["directfit"])

    def test_draw(self):
        for k in range(8):
            s = 222356001 + 100 * k
            R, F, M, ask = c.development(s, k)
            a, b, d, _, fn, _ = c.agent.device(s, k)
            for i, j in ((a, R), (b, F), (d, M)):
                np.testing.assert_array_equal(i, j)
            obs = c.sampler.net.observations(s, R, ask)
            ref = c.sampler.net.observations(s, a, fn)
            np.testing.assert_array_equal(obs[0][2], ref[0][2])
            ix = c.sampler.sample(s, F, obs[0], obs[1])
            y, col = ask(F.reshape(-1, 6)[ix], ix, True)
            np.testing.assert_array_equal(y, fn(b.reshape(-1, 6)[ix], ix))
            self.assertTrue((col < R.shape[-1]).all())

    def test_gain(self):
        p = np.asarray([[0.8, 0.2], [0.05, 0.95]])
        q = p[:, ::-1]
        y = np.array([1, 1])
        np.testing.assert_allclose(c.gain(p, q, y), [0.6, -0.9])
        np.testing.assert_allclose(c.gain(q, p, y), [-0.6, 0.9])

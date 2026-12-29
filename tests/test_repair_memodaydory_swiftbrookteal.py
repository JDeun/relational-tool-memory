import unittest

import numpy as np
import rtm_repair_memodaydory_swiftbrookteal as d


class TestLayer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trained = d.fit(159056001, n=1024)

    def test_ends(self):
        row = d.trial(159056100, 0, self.trained, 256)
        for k in ("plain", "hard", "mix"):
            self.assertEqual(row["scores"][k], row["scores"]["memory"])

    def test_arms(self):
        for k in d.c.CASES:
            self.assertLess(
                d.trial(159056200 + k, k, self.trained, 256)["error"], 2e-12
            )

    def test_gradient(self):
        _, base, ops, cal = self.trained
        job = d.c.Job(159056330, 64, 1)
        r = np.linspace(-0.8, 0.8, 128)
        u = d.query(job, r, cal)[0][:, 1]
        h, f, o = d.features(job.x, r, u)
        y = job.general
        for key, V in ops.items():
            p, cache = d.s.forward(base, h, f, o, V, key)
            g = d.s.backward(base, h, f, o, p, y, cache, key)[0]
            a, b = np.unravel_index(abs(g[4:]).argmax(), g[4:].shape)
            step = np.zeros_like(V)
            step[a + 4, b] = 1.0e-6

            def fun(M, key=key):
                return -np.log(
                    d.s.forward(base, h, f, o, M, key)[0][np.arange(len(y)), y]
                ).mean()

            self.assertAlmostEqual(
                g[a + 4, b], (fun(V + step) - fun(V - step)) / 2.0e-6, places=6
            )

    def test_shapes(self):
        self.assertTrue(
            all(v.shape == (8, 32) and np.any(v[4:]) for v in self.trained[2].values())
        )

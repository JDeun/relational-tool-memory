import unittest

import numpy as np
import rtm_repair_memodaydory_redhillpipit as x


class Joint(unittest.TestCase):
    def test_joint(self):
        seed = 268766001
        rng = x.a.stream(seed, 99, 0)
        state = x.b.start(rng.normal(size=16))
        st = rng.random((10,) + state.shape)
        st /= st.sum()
        for n in (1, 7, 13, 24):
            ev = rng.random((10, 2))
            signs = rng.integers(2, size=n)
            w = rng.normal(size=(2, 4))
            a = x.update(st, ev, signs, w)
            b = x.update(st, ev, signs, w, "direct")
            np.testing.assert_allclose(a, b, atol=1e-15, rtol=1e-12)
            q = x.marginal(x.update(st, ev, signs, w, "product"))
            np.testing.assert_allclose(q, x.factor(q), atol=1e-14)

    def test_real(self):
        seed = 268766001
        params = x.h.fit(seed)
        for k, j in [(3, False), (4, True)]:
            report = x.trial(seed, k, params, "absent", j)
            self.assertEqual(report["scores"]["direct"], report["scores"]["memory"])
            self.assertEqual(report["diag"]["revision"], 3)

import unittest

import numpy as np
import rtm_repair_memodaydory_mistfordfinch as b


class TestInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = b.fit(162356001)

    def test_models(self):
        for k in b.a.CASES:
            self.assertLess(
                b.trial(162356200 + k, k, self.model, 128)["error"], 2.0e-12
            )

    def test_identity(self):
        t = b.Episode(162356301, 128, 8, b.r.NEG)
        t.observe()
        v, p, _, u = b.features(t, self.model)
        rows = b.channels(t.x, t.inv, self.model[2].kernel, v, p, u)
        eq = t.x.left == t.x.right
        np.testing.assert_allclose(rows[eq, 0].sum(1), rows[eq, 1].sum(1))
        z = b.direct(rows, b.r.FLAT)
        np.testing.assert_array_equal(b.answer(z), b.individual(z))

    def test_partial(self):
        t = b.Episode(162356302, 64, 8, np.array([[0.0, 0.0], [0.0, 1.0]]), True)
        self.assertTrue(((t._renamed != np.arange(8)).sum(1) == 2).all())

    def test_mass(self):
        for m in [b.r.NEG, b.r.POS]:
            np.testing.assert_allclose(b.independent(m), b.r.FLAT)

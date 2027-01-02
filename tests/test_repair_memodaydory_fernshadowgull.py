import unittest

import numpy as np
import rtm_repair_memodaydory_fernshadowgull as b


class Hazard(unittest.TestCase):
    def test_blind(self):
        p = np.eye(3)
        np.testing.assert_array_equal(b.advance(p, np.full(3, 0.5)) @ b.a.f.SIG, 0)

    def test_flip(self):
        v = np.eye(3)
        np.testing.assert_array_equal(b.advance(v, np.ones(3)), v[:, ::-1])

    def test_model(self):
        model = b.a.c.fit(176556001)
        p = b.training(176556001, model[0], 2048)
        for k in range(8):
            b.trial(176556101 + k, k, model, p, 64)

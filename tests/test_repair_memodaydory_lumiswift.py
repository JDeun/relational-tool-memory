import unittest

import numpy as np
import rtm_repair_memodaydory_lumiswift as p


class Mixing(unittest.TestCase):
    def test_exact(self):
        rng = np.random.default_rng(118199001)
        tab = rng.dirichlet(np.ones(16), size=16)
        risk = rng.random((16, 4))
        out = p.soften(tab, risk)
        exp = np.zeros_like(tab)
        for j in range(16):
            pr = np.where((j >> np.arange(4)) & 1, risk, 1 - risk).prod(1)
            exp += tab[:, p.INDEX ^ j] * pr[:, None]
        np.testing.assert_allclose(out, exp)
        np.testing.assert_allclose(p.soften(tab, np.zeros_like(risk)), tab)
        np.testing.assert_allclose(p.soften(tab, np.full_like(risk, 0.5)), 1 / 16)

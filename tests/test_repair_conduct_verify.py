import unittest

import numpy as np
import rtm_repair_conduct_verify as v


class Test(unittest.TestCase):
    def test_random(self):
        rng = np.random.default_rng(7311)
        raw = rng.normal(size=(2, 4, 128, 2, 6))
        raw[:, 0, :50, :, 0] = 0
        key = rng.integers(2, size=128)
        mass = rng.dirichlet(np.ones(17), size=(5, 5))
        slot = np.arange(128) % 16
        state = rng.integers(4, size=v.p.prior.prev.PATH)
        expected = v.s.integrate(key, {"raw": raw, "slot": slot, "state": state}, mass)
        np.testing.assert_allclose(
            expected, v.aggregate(key, raw, state, slot, mass), atol=1e-12
        )

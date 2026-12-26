import unittest

import numpy as np
import rtm_repair_useagain_policy as p
from rtm_repair_useagain_check import rebuild


class Reuse(unittest.TestCase):
    def test_boundaries(self):
        conf = np.array([0, 0.5 - 2e-12, 0.5, 0.749, 0.75 - 5e-13, 0.75, 1])
        np.testing.assert_array_equal(p.modes(conf), [0, 0, 1, 1, 2, 2, 2])
        with self.assertRaises(ValueError):
            p.modes(np.array([1.1]))

    def test_visibility(self):
        rng = np.random.default_rng(7216)
        q = rng.random((4, 16))
        q[:, :2] = [0, 1]
        c = np.linspace(0, 1, 17)
        x = np.tile(
            p.old.H[:, :, None, None] * np.array([1, -1])[None, None, :, None],
            (1, 1, 1, 16),
        )
        states = p.old.states(q, x, np.stack((c, c)))
        act = p.stop.choose(q, c, x, states)
        calls, state = (act[k][..., 1, :].copy() for k in ("calls", "state"))
        result = p.decide(q, c, x, calls, state)
        np.testing.assert_allclose(
            result["confidence"], rebuild(q, c, calls, state), atol=1e-12, rtol=0
        )
        calls[0, 0, 0, 0, 0, 0] = (int(calls[0, 0, 0, 0, 1, 0]) + 1) % 3
        with self.assertRaises(ValueError):
            p.decide(q, c, x, calls, state)

import unittest

import numpy as np
from rtm_preserve_writer import MODES, edit, initial, target


class WriterTest(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(305)
        self.x = r.normal(size=(24, 48))
        self.base = r.normal(size=24)
        self.a = [0, 1] * 4
        self.b = [1, 0] + self.a[2:]

    def test_full(self):
        x = self.x
        w = initial(x, self.base, self.a)
        states = {k: edit(x, self.base, w, self.a, self.b, k) for k in MODES}
        for k in ("select", "kernel", "refit"):
            np.testing.assert_allclose(
                x @ states[k] + self.base, target(self.base, self.b), atol=1e-10
            )
            np.testing.assert_allclose(states[k], states["select"], atol=1e-10)
        for k in ("all", "shuffle", "frozen"):
            np.testing.assert_allclose(states[k], w, atol=1e-10)
        self.assertGreater(np.linalg.norm(states["plain"] - states["select"]), 0.01)

    def test_saturated(self):
        x = self.x[:, :16]
        w = initial(x, self.base, self.a)
        for k in MODES:
            np.testing.assert_equal(edit(x, self.base, w, self.a, self.a, k), w)
        for k in ("select", "kernel"):
            np.testing.assert_equal(edit(x, self.base, w, self.a, self.b, k), w)
        with self.assertRaises(ValueError):
            edit(x, self.base, w, self.a, self.b, "unknown")

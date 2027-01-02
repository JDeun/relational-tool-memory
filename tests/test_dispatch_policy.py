import unittest

import numpy as np
import rtm_dispatch_policy as p


class TestDispatchPolicy(unittest.TestCase):
    def test_uninformative(self):
        v = np.random.default_rng(1).normal(size=(3, 2, 104))
        actual = p.attenuate(v, np.full(4, 0.5))
        np.testing.assert_array_equal(actual, 0.5)

    def test_flip(self):
        x = np.array([2.0, -1.0, 0.7])
        v = p.attenuate(p.orient(x), p.Q)
        np.testing.assert_allclose(v + v[::-1], 1)
        d = p.inspect(p.states(v))
        self.assertEqual(d["decisions"].shape, (4, 3, 4, 3))

    def test_consistent_state_mapping(self):
        np.testing.assert_allclose(
            p.states(np.array([1.0, 0.0])), [[0.17, 0, 0.7, 0.13], [0.17, 0.7, 0, 0.13]]
        )
        with self.assertRaises(ValueError):
            p.states(np.nan)

    def test_label_permutation_outside_calibration(self):
        rng = np.random.default_rng(9)
        x = {
            "features": rng.normal(size=(104, 3)),
            "logits": rng.normal(size=(3, 4, 104, 2, 2)),
        }
        for k in ("raw", "direct", "code"):
            x[k] = rng.normal(size=104)
        old = p.margins(x, np.arange(40, 56))
        for k in ("raw", "direct", "code", "features"):
            x[k][56:] += 300.0
        x["logits"][:, :, 56:] += 300.0
        new = p.margins(x, np.arange(40, 56))
        for k in ("linear", "scale", "validation"):
            np.testing.assert_array_equal(old[k], new[k])

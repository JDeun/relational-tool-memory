import unittest

import numpy as np
import rtm_repair_directionref_policy as p


class ControlInputs(unittest.TestCase):
    def test_pay_for_observed_inputs_only(self):
        h = p.beliefs(p.OBS, p.C)
        y, r, a = p.OBS.T
        for t in (-1, 0, 1):
            for s in (-1, 1):
                ref = h[:, 0, (y == t) & (a == s)]
                np.testing.assert_array_equal(ref, 0.81 * t * s)
            for s in (-1, 0, 1):
                pair = h[:, 1:, (y == t) & (r == s)]
                np.testing.assert_array_equal(pair[..., 0], pair[..., 1])
        np.testing.assert_array_equal(h[-1, 2:5], 0)
        np.testing.assert_array_equal(h[:, 4], 0)

    def test_flip(self):
        h = p.beliefs(p.OBS, p.C)
        np.testing.assert_array_equal(h[:, 0], h[:, 0, ::-1])
        np.testing.assert_array_equal(h[:, 1:], -h[:, 1:, ::-1])

    def test_real_marker(self):
        run = p.reference(p.tools.call)
        np.testing.assert_array_equal(run[:, :, 0], run[:, :, 3])
        with self.assertRaises(ValueError):
            p.reference(lambda *_: ("same", "always fixed"))
        with self.assertRaises(ValueError):
            p.reference(lambda i, s, j: (str(s), str(s)))

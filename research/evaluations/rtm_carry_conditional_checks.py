"""Cause mixing, unsupported alternatives, and prefix validity."""

import unittest

import numpy as np
import rtm_carry_conditional as study
import rtm_carry_state_checks as dense


class ConditionTests(unittest.TestCase):
    def test_known_and_unsupported(self):
        p = np.array(
            [
                [[0.3, 0.2], [0.0, 0.2], [0.3, 0.0]],
                [[0.75, 0.25], [0.0, 0.0], [0.0, 0.0]],
            ]
        )
        v, m = study.condition(p)
        np.testing.assert_allclose(v[0], [0.4, 0.4, 1.0, 0.0, 0.4])
        np.testing.assert_allclose(v[1], [0.25] * 5)
        np.testing.assert_allclose(m[0], [0.5, 0.2, 0.3])

    def test_future(self):
        *_, row, _s = dense.inputs(5, 64)
        mix = study.prior.components()[0][None]
        ref = study.condition(study.prior.run(row, mix)[0])[0]
        alt = tuple(x.copy() for x in row)
        alt[-1][20:] *= 0.01
        updated = study.condition(study.prior.run(alt, mix)[0])[0]
        np.testing.assert_array_equal(ref[:, :20], updated[:, :20])
        self.assertGreater(abs(ref[:, 20:] - updated[:, 20:]).max(), 1e-6)
        np.testing.assert_allclose(
            ref[:, 0], np.broadcast_to(ref[:, 0, :1], ref[:, 0].shape)
        )

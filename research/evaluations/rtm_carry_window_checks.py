"""Bounded replay agrees with independently masked histories."""

import unittest

import numpy as np
import rtm_carry_state_checks as dense
import rtm_carry_window as study


class RollingTests(unittest.TestCase):
    def test_restart_and_boundaries(self):
        *_, row, s = dense.inputs(5, 64)
        base = study.state.kernel(row, np.zeros_like(s[:1]))[2][0, ..., 1].sum(-1)
        full = study.state.kernel(row, s)[2][..., 1].sum(-1)
        for age in (1, 4, 7, 64):
            removed, p = study.window(row, s, age)
            np.testing.assert_allclose(removed, base, rtol=0, atol=1e-12)
            np.testing.assert_allclose(p[:, :age], full[:, :age], rtol=0, atol=1e-12)
            np.testing.assert_allclose(
                p, study.reference(row, s, age), rtol=0, atol=1e-12
            )

    def test_delete_and_future(self):
        *_, row, s = dense.inputs(5, 16)
        p = study.window(row, s, 4)[1]
        alt = s.copy()
        alt[:, 5] = 0
        q = study.window(row, alt, 4)[1]
        np.testing.assert_array_equal(p[:, :5], q[:, :5])
        self.assertGreater(abs(p[:, 5] - q[:, 5]).max(), 1e-9)
        np.testing.assert_array_equal(p[:, 9:], q[:, 9:])

    def test_base_has_no_corrections(self):
        *_, row, s = dense.inputs(5, 16)
        with self.assertRaises(AssertionError):
            study.state.kernel(row, s, restart=np.zeros(s.shape[:2], dtype=bool))
        for invalid in (0, 17):
            with self.assertRaises(AssertionError):
                study.window(row, s, invalid)

"""Endpoint, masking, fitting and admission checks for recovery controls."""

import unittest

import numpy as np
import rtm_carry_online_current_recovery_gate_score as score

gate = score.gate


class Recovery(unittest.TestCase):
    def test_boundaries(self):
        z = np.array([0, 0.25, 0.5, 0.75, 1])
        p = gate.forecast(np.full_like(z, 0.5), np.full_like(z, 0.2), z, [0.5, -0.5])
        np.testing.assert_allclose(
            p,
            [
                [0.7, 0.6, 0.5, 0.4, 0.3],
                [0.7, 0.7, 0.3, 0.3, 0.3],
                [0.7, 0.7, 0.5, 0.5, 0.5],
                [0.6, 0.6, 0.4, 0.4, 0.4],
            ],
        )

    def test_clip_and_mask(self):
        q = np.array([0.95, 0.05, 0.2])
        p = gate.forecast(
            q, np.array([0.1, -0.1, 0]), np.array([0.0, 0.0, 0.9]), [1, 0]
        )
        np.testing.assert_array_equal(p, [[1.0, 0.0, 0.2]] * 4)
        with self.assertRaises(AssertionError):
            gate.forecast(q, q, q + 1, [1, 0])

    def test_two_optima(self):
        q = np.full((2, 9, 64), 0.5)
        d = q * 0.3
        y = np.zeros((2, 64))
        y[0] = 1.0
        z = 1 - y[:, None] + np.zeros_like(q)
        a, n = gate.split(q, d, z, y)
        np.testing.assert_array_equal(a, [1, -1])
        np.testing.assert_array_equal(n, [1, 1])
        a, n = gate.split(q, d, z * 0, y)
        self.assertEqual(a[1], 0.0)
        np.testing.assert_array_equal(n, [2, 0])

    def test_edges(self):
        rows = {
            "relationOff": {
                k: {"bounds": [1e-6, 1.0]} for k in ("all", "returnedRule")
            },
            "scalar": {"all": {"bounds": [-0.00002, 1.0]}},
            "none": {k: {"mean": 0.0} for k in score.prior.previous.PROTECT},
        }
        self.assertTrue(all(score.decision(rows).values()))
        rows["relationOff"]["all"]["bounds"][0] = 0.0
        rows["scalar"]["all"]["bounds"][0] = -0.00002001
        self.assertFalse(score.decision(rows)["overall"])
        self.assertFalse(score.decision(rows)["scalar"])

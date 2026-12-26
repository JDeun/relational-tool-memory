"""Invariants for credit attribution and provenance sensitivity."""

import unittest

import numpy as np
import rtm_cause_credit as credit
import rtm_experience_gate as gate
import rtm_reuse_boundary as boundary
import torch


class CreditChecks(unittest.TestCase):
    def test_boundaries(self):
        gain = np.array([[0.75, 0.25], [0.5, 0.5], [0.25, 0.1], [0.3, 0.7], [0.5, 0.4]])
        np.testing.assert_array_equal(boundary.minimum(gain, 0.5), [0.5, 0, np.inf, 0, 1])

    def test_numerical_replay_preserves_exact_context(self):
        x = np.array([[0.1, 0.5, 0.3, 0.5]])
        ctx = np.array([1])
        rows = gate.encode(x, ctx)
        rows[0][1][0] += 1e-15
        self.assertIs(gate.verified_rows(x, ctx, rows), rows)
        rows[0][0] = 2
        with self.assertRaises(AssertionError):
            gate.verified_rows(x, ctx, rows)
        rows[0][0] = 1
        rows[0][1][0] += 0.001
        with self.assertRaises(AssertionError):
            gate.verified_rows(x, ctx, rows)

    def test_factorization_and_no_future_witness(self):
        torch.set_num_threads(1)
        gen = torch.Generator().manual_seed(77801)

        def mass(*dims):
            a = torch.rand(*dims, generator=gen, dtype=torch.float64)
            return a / a.sum(-1, keepdim=True)

        prior, first = mass(2, 7)
        rows = []
        for i in range(12):
            point = 1 + i % 3
            witness = i % 2
            obs = mass(7, 16) * (((torch.arange(16) >> point) & 1) == witness)
            rows.append((obs, mass(7, 16), point, witness))
        ledger = {3: 0, 7: 1, 11: 0}
        table = credit.trace(first, prior, rows, ledger)
        path, _ = credit.regime.trace(first, prior, rows, ledger)
        credit.validate(table, path)
        alt = credit.trace(first, prior, rows, ledger | {11: 1})
        np.testing.assert_array_equal(table[:-1], alt[:-1])
        self.assertGreater(np.max(np.abs(table[-1] - alt[-1])), 1e-6)


if __name__ == "__main__":
    unittest.main()

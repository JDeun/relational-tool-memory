"""Ensure consistent RTM cause weights under outcome exchange."""

import unittest

import rtm_carry_probe_invariant as run
import torch


class Invariant(unittest.TestCase):
    def test_ties_and_zero(self):
        x = torch.zeros(4, 2, 8, dtype=torch.float64)
        x[1, 0, 0] = 1.0
        x[1, 1, 5] = 1.0
        x[2, 0, 7] = -0.25
        x[3, 1, 3] = 1.0
        z = run.checked(x)
        self.assertTrue(torch.equal(z[1:3], run.flip(x[1:3])))
        self.assertTrue(torch.equal(z[3], x[3]))
        self.assertTrue(torch.equal(z[0], x[0]))

    def test_complement(self):
        gen = torch.Generator().manual_seed(1891)

        def rand(*shape):
            return torch.rand(shape, generator=gen, dtype=torch.float64)

        x = rand(2, 10, 2, 8)
        z = run.checked(x)
        self.assertTrue(torch.equal(z[..., 1, 6:], x[..., 1, 6:]))
        self.assertTrue(torch.equal(z[..., 0, 6], x[..., 0, 6]))
        b = rand(2, 10, 3, 2)
        w = rand(2, 8, 8)

        def predict(a, mass):
            f = run.study.write(run.canonical(a).reshape(-1, 2, 8), w).reshape(
                2, 10, 8, 2
            )
            return run.study.predict(mass, f.prod(-1))

        torch.testing.assert_close(
            predict(x, b), 1 - predict(run.flip(x), b.flip(-1)), rtol=0, atol=1e-14
        )

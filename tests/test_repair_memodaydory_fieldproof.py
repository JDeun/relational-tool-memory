"""Audit disjoint field edits with a separate toy layout."""

import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from rtm_repair_memodaydory_fieldproof import identity, replay
    from rtm_repair_memodaydory_fieldtrial import record


@unittest.skipIf(torch is None, "requires torch")
class Proof(unittest.TestCase):
    def test_diameter_with_two_fields(self):
        mass = np.array([[[[0.45, 0.05], [0.05, 0.45]]]])
        means = np.array([[[[[1.0], [1.0]], [[-2.0], [1.0]]]]])
        diff, limit = identity(mass, means, 1.0)
        np.testing.assert_allclose(diff, [[[-1.2]]])
        np.testing.assert_allclose(limit, [[1.2]])

    def test_exact_neutral_and_positive_bound(self):
        means = np.arange(12).reshape(1, 1, 3, 2, 2)
        mass = np.array([[[[0.1, 0.05], [0.2, 0.1], [0.3, 0.15]]]])
        diff, limit = identity(mass, means, 0.25)
        np.testing.assert_array_equal(diff, 0.0)
        np.testing.assert_array_equal(limit, 0.0)
        mass[0, 0, 1, 1] = 0.2
        diff, limit = identity(mass, means, 0.25)
        self.assertTrue((np.linalg.norm(diff, axis=-1) <= limit).all())

    def test_synthetic_replay_and_corruption(self):
        rng = torch.Generator().manual_seed(303)
        q, k, v = (
            torch.randn(1, h, 11, 5, generator=rng, dtype=torch.float64)
            for h in (4, 2, 2)
        )
        spans = torch.tensor([[[[2, 2], [5, 6]], [[3, 3], [7, 8]]]])
        for mode, shares in (("mixed", [0.25, 0.75]), ("target", [1.0, 1.0])):
            args = (q, k, v, spans, torch.tensor([9]), q.new_tensor([shares]))
            row = record(mode, args)
            err = replay(mode, args, row)
            self.assertLess(max(err.values()), 1e-11)
            self.assertEqual("formula" in err, mode == "target")
            for key in row:
                with (
                    self.subTest(key=key, mode=mode),
                    self.assertRaises((ValueError, AssertionError, ArithmeticError)),
                ):
                    replay(mode, args, {**row, key: row[key] + 0.01})

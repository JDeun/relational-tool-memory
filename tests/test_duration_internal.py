import unittest

import numpy as np
import torch
from rtm_carry_online_budget_duration_internal import local


def unchanged(ctx, z):
    return z


class TestReplacement(unittest.TestCase):
    def test_replacement(self):
        shared = np.zeros((3, 43))
        shared[:, 1] = 1
        shared[:, 8] = 0.5
        shared[:, 10] = 0.2
        obs = (None, None, None, shared, None, np.full(3, 0.6))
        raw = np.full((3, 10, 3), 0.4)
        stats = torch.zeros((5, 288), dtype=torch.float64)
        model = local.TwoGain(stats)
        args = obs, raw, [model] * 3, [unchanged] * 4
        alt = torch.full((3,), 0.9, dtype=torch.float64)
        before = local.forecast(*args)
        np.testing.assert_array_equal(before, local.forecast(*args, replacement=alt))
        # The alternative would change the observation bin if used before routing.
        old = local.indices(torch.from_numpy(shared), torch.from_numpy(obs[5]))
        new = local.indices(torch.from_numpy(shared), alt)
        self.assertTrue((old != new).all())
        model.table[0, old] = 0.5
        original = local.forecast(*args)
        after = local.forecast(*args, replacement=alt)
        np.testing.assert_array_equal(after[:, 6], original[:, 0])
        np.testing.assert_allclose(after[:, [0, 1, 2, 3, 4, 5, 7, 14]], 0.65)
        np.testing.assert_array_equal(after[:, 8:14], original[:, 8:14])
        with self.assertRaises(ValueError):
            local.forecast(*args, replacement=alt * 2)

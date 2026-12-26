"""Information timing and equivalence checks for refreshed relation writes."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_refresh_score as run

reader = run.reader


class Refresh(unittest.TestCase):
    def test_visibility(self):
        steps = np.array([[1, 2, 4, 9, 14, 16, 34, 63]])
        stop = np.array([[0, 3]])
        active = np.arange(64) >= np.array([[[3], [11]]])
        slot, changed = run.indices(steps, stop, active)
        np.testing.assert_array_equal(reader.T[slot][0, 0, :6], [0, 0, 0, 1, 2, 2])
        np.testing.assert_array_equal(reader.T[slot][0, 1, 9:16], [3, 3, 3, 3, 3, 4, 4])
        np.testing.assert_array_equal(changed[0, 1, :14], False)
        with self.assertRaises(AssertionError):
            run.indices(steps, stop, np.roll(active, 1, -1))

    def test_frozen_experience(self):
        rng = np.random.default_rng(256101)
        x = rng.random((1, 1, 8, 2, 8))
        chosen = np.array([[[0, 0, 1, 1]]])
        steps = np.array([[1, 2, 4, 9, 14, 16, 34, 63]])
        old = x[:, :, :4].copy()
        old[..., 0, :] = x[0, 0, chosen, 0, :]
        old[..., 1, 1] = (steps[:, :4] - steps[0, chosen]) / 63
        old[..., 1, 5:] = x[:, :, :4, 1, :][..., [2, 3, 1]]
        a = reader.refresh(x, old, chosen, steps)
        x[:, :, 6:, 1, 1:4] = 0
        b = reader.refresh(x, old, chosen, steps)
        np.testing.assert_array_equal(a[..., 0, :], b[..., 0, :])
        np.testing.assert_array_equal(a[:, :, reader.T < 6], b[:, :, reader.T < 6])
        self.assertTrue((a[:, :, reader.T >= 6] != b[:, :, reader.T >= 6]).any())

    def test_rates(self):
        rng = np.random.default_rng(256102)
        keys = rng.integers(0, 80, (8, 9, 64))
        z = rng.normal(size=(8, 9, 4))
        params = {"centers": rng.normal(size=(80, 4)), "coef": rng.normal(size=(80, 4))}
        base = rng.random(80)
        np.testing.assert_array_equal(
            run.updated(
                keys, base, np.broadcast_to(z[..., None, :], (*keys.shape, 4)), params
            ),
            run.original.adjust(keys, base, z, params),
        )


if __name__ == "__main__":
    unittest.main()

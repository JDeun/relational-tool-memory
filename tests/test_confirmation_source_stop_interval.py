"""Synthetic checks for paired environment resampling and simultaneous bands."""

import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_stop_interval as m


class StopInterval(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1548)
        self.groups = rng.permutation(np.repeat(np.arange(32), 20))
        self.x = rng.normal(size=(640, 2, 3, 5))

    def test_unsorted_groups_against_explicit_sampling_across_blocks(self):
        draws, seed = 263, 888
        self.x[:, 1, 2, 3] *= 21
        raw, summary = m.bootstrap(self.x, self.groups, draws, seed)
        self.assertEqual(raw.shape, (draws, 2, 3, 4))
        self.assertEqual(raw.dtype, np.float64)
        self.assertEqual(set(summary), {"gain", "lo", "hi", "familyLo", "familyHi"})
        rng = np.random.default_rng(seed)
        members = np.stack([np.flatnonzero(self.groups == g) for g in range(32)])
        expected = []
        for _ in range(draws):
            pos = rng.integers(20, size=(32, 20))
            indices = members[np.arange(32)[:, None], pos].ravel()
            sample = self.x[indices]
            expected.append((sample[..., 1:] - sample[..., 0:1]).mean(0))
        expected = np.stack(expected)
        np.testing.assert_allclose(raw, expected, rtol=0, atol=1e-13)
        gain = (self.x[..., 1:] - self.x[..., 0:1]).mean(0)
        low, high = np.percentile(expected, [2.5, 97.5], axis=0)
        max_err = np.abs(expected - gain).reshape(draws, -1).max(1)
        radius = np.sort(max_err)[int(np.ceil(0.95 * (draws - 1)))]
        self.assertGreater(radius, np.quantile(max_err, 0.95))
        for key, value in (
            ("gain", gain),
            ("lo", low),
            ("hi", high),
            ("familyLo", gain - radius),
            ("familyHi", gain + radius),
        ):
            self.assertEqual(summary[key].shape, (2, 3, 4))
            np.testing.assert_allclose(summary[key], value, rtol=0, atol=1e-13)

    def test_stratum_constants_and_shared_environment_offsets(self):
        # Arbitrarily large common environment losses cancel before resampling.
        x = np.arange(640, dtype=float)[:, None, None, None] * 1024
        costs = x + self.groups[:, None, None, None] * np.array([0, 1, -1])
        raw, summary = m.bootstrap(costs, self.groups.astype(np.uint64))
        self.assertEqual(raw.shape, (4096, 1, 1, 2))
        expected = np.array([[[15.5, -15.5]]])
        np.testing.assert_array_equal(raw, np.broadcast_to(expected, raw.shape))
        for v in summary.values():
            np.testing.assert_array_equal(v, expected)

    def test_same_draws_for_models_seeds_and_contrasts(self):
        x = np.zeros((640, 2, 2, 3))
        x[:, 0, 0, 1] = np.arange(640)
        x[:, 1, 1, 2] = -4 * x[:, 0, 0, 1]
        raw, d = m.bootstrap(x, self.groups, draws=51)
        np.testing.assert_array_equal(raw[:, 1, 1, 1], -4 * raw[:, 0, 0, 0])
        np.testing.assert_array_equal(raw[:, 0, 0, 1], 0)
        self.assertGreater(d["familyHi"][0, 0, 1], 0)
        self.assertEqual(d["hi"][0, 0, 1], 0)
        self.assertFalse(np.array_equal(raw, m.bootstrap(x, self.groups, 51, 77)[0]))
        np.testing.assert_array_equal(raw, m.bootstrap(x, self.groups, 51, 569500)[0])

    def test_reject_unbalanced_groups_or_malformed_costs(self):
        wrong = self.groups.copy()
        wrong[0] = (wrong[0] + 1) % 32
        for groups in (
            wrong,
            self.groups[:-1],
            self.groups + 1,
            self.groups - 1,
            self.groups.astype(float),
        ):
            with self.assertRaises(ValueError):
                m.bootstrap(self.x, groups, 1)
        for costs in (
            self.x[:-1],
            self.x[:, 0],
            self.x[:, :0],
            self.x[..., :1],
            self.x.astype(np.float32),
            self.x * np.nan,
        ):
            with self.assertRaises(ValueError):
                m.bootstrap(costs, self.groups, 1)
        for draws, seed in (
            (0, 1),
            (-1, 1),
            (True, 1),
            (1.5, 2),
            (1, False),
            (1, -1),
            (1, 0.2),
        ):
            with self.assertRaises(ValueError):
                m.bootstrap(self.x, self.groups, draws, seed)


if __name__ == "__main__":
    unittest.main()

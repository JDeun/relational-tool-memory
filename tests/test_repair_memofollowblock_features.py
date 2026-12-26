"""Synthetic profile selection with whole training families withheld."""

import unittest

import numpy as np
from rtm_repair_memofollowblock_features import coefficients, replay


def fixture():
    rng = np.random.default_rng(1903)
    group = rng.permutation(np.repeat(np.arange(16), 8))
    state = np.stack([rng.permutation(8) for _ in range(256)])
    a, b = rng.integers(2, size=(2, 256, 8))
    q, m, p = state // 4, state // 2 % 2, state % 2
    bits = np.stack((a, a ^ m, b, b ^ p, q), axis=-1)
    choices = np.stack((q, m, p, 1 ^ (m ^ p)), axis=2)
    train = choices[np.arange(128), :, np.arange(128) % 4]
    train[4::8] ^= 1
    emb = rng.normal(size=(256, 19)).astype(np.float32)
    emb[128:] = emb[:128]
    return emb, bits, train, group


class BlockProfiles(unittest.TestCase):
    def test_training_exclusion_and_full_test_access(self):
        emb, bits, train, group = fixture()
        expected = np.eye(4)[np.arange(128) % 4]
        expected[4::8] *= -1
        for solve in (coefficients, replay):
            c, near = solve(emb, bits, train, group)
            self.assertEqual(c.shape, (256, 4))
            self.assertEqual(c.dtype, np.float64)
            self.assertTrue((group[near[:128]] != group).all())
            np.testing.assert_array_equal(near[128:], np.arange(128))
            np.testing.assert_array_equal(c, expected[near])
            held = group == 7
            changed = train.copy()
            changed[held] ^= 1
            after, idx = solve(emb, bits, changed, group)
            np.testing.assert_array_equal(idx, near)
            np.testing.assert_array_equal(after[:128][held], c[:128][held])
            np.testing.assert_array_equal(after[128:][held], -c[128:][held])

    def test_replay_and_holdout_isolation(self):
        emb, bits, train, group = fixture()
        rng = np.random.default_rng(31)
        train = rng.integers(2, size=train.shape, dtype=np.uint8)
        emb = rng.normal(size=(256, 11))
        c, near = coefficients(emb, bits, train, group)
        check, idx = replay(emb, bits, train, group)
        np.testing.assert_array_equal(near, idx)
        np.testing.assert_array_equal(c, check)
        emb[-1] = 1e300
        changed, other = coefficients(emb, bits, train, group)
        np.testing.assert_array_equal(changed[:-1], c[:-1])
        np.testing.assert_array_equal(other[:-1], near[:-1])

    def test_tie_selects_first_eligible(self):
        emb, bits, train, group = fixture()
        group = np.repeat(np.arange(16), 8)
        for solve in (coefficients, replay):
            for value in (0, 1):
                emb[:] = value
                _, nearest = solve(emb, bits, train, group)
                np.testing.assert_array_equal(nearest[:8], 8)
                np.testing.assert_array_equal(nearest[8:], 0)

    def test_invalid_groups_and_missing_test_states(self):
        emb, bits, train, group = fixture()
        bad = group.copy()
        bad[0] = (bad[0] + 1) % 16
        for solve in (coefficients, replay):
            for g in (bad, group + 1, group[:-1], group.astype(float)):
                with self.assertRaisesRegex(ValueError, "group"):
                    solve(emb, bits, train, g)
            invalid = bits.copy()
            invalid[255, 4] = invalid[255, 7]
            with self.assertRaisesRegex(ValueError, "eight"):
                solve(emb, invalid, train, group)
            with self.assertRaisesRegex(ValueError, "train"):
                solve(emb, bits, np.tile(train, (2, 1)), group)
            with self.assertRaisesRegex(ValueError, "embeddings"):
                solve(emb[:, :0], bits, train, group)

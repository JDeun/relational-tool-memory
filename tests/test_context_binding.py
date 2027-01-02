"""Synthetic checks of paired writes and the ten contextual readouts."""

import unittest

import numpy as np
import rtm_context_binding as binding


def _unit(row):
    norm = np.linalg.norm(row)
    return row / norm if norm else np.zeros_like(row)


def _reference(h, e, r):
    # Work a single question at a time. The original baseline remains fixed
    # when the permuted four-corner contrast replaces the interaction.
    baseline, both, episode, relation, shuffled, together, one, other = h
    cross = (both - relation) - (episode - baseline)
    contrast = (together - other) - (one - shuffled)
    base = _unit(baseline)
    channels = (
        cross,
        both - baseline,
        episode - baseline,
        relation - baseline,
        episode + relation - 2 * baseline,
        contrast,
        e * r,
        np.r_[e, r],
    )
    mixed = [np.r_[base, _unit(channel)] for channel in channels]
    return mixed[0], base, *mixed[1:], _unit(cross)


class TestContextBinding(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3838)
        self.records = rng.normal(size=(14, 7))
        self.x = rng.normal(size=(5, 7))
        self.dev = np.array([8, 1, 3, 12])
        self.ids = np.array([[1, 2, 4], [5, 6, 7], [8, 7, 9], [5, 4, 2], [0, 6, 2]])
        self.h = rng.integers(-20, 21, size=(8, 5, 7)).astype(float)

    def test_raw_development_center_and_query_scale(self):
        for x in (self.records, self.x, self.dev, self.ids):
            x.flags.writeable = False
        e, r = binding.writes(self.x, self.records, self.ids, self.dev)
        center = sum(self.records[i] for i in self.dev) / len(self.dev)
        self.assertEqual(e.shape, self.x.shape)
        self.assertEqual(r.shape, self.x.shape)
        for j, (note, a, b) in enumerate(self.ids):
            scale = np.linalg.norm(self.x[j]) / 10
            for actual, direction in (
                (e[j], self.records[note] - center),
                (r[j], self.records[a] - self.records[b]),
            ):
                np.testing.assert_allclose(
                    actual, scale * _unit(direction), atol=1e-12, rtol=0
                )
                self.assertAlmostEqual(np.linalg.norm(actual), scale, delta=1e-12)

    def test_reversal_unrelated_records_and_repair(self):
        e, r = binding.writes(self.x, self.records, self.ids, self.dev)
        reverse = self.ids[:, [0, 2, 1]]
        e2, r2 = binding.writes(self.x, self.records, reverse, self.dev)
        np.testing.assert_allclose(e2, e, atol=1e-12, rtol=0)
        np.testing.assert_allclose(r2, -r, atol=1e-12, rtol=0)
        records = self.records.copy()
        records[13] += 1e5
        e3, r3 = binding.writes(self.x, records, self.ids, self.dev)
        np.testing.assert_array_equal(e3, e)
        np.testing.assert_array_equal(r3, r)
        records[6] *= -1
        e4, r4 = binding.writes(self.x, records, self.ids, self.dev)
        np.testing.assert_array_equal(e4, e)
        np.testing.assert_array_equal(r4[[0, 2, 3]], r[[0, 2, 3]])
        self.assertFalse(np.allclose(r4[[1, 4]], r[[1, 4]]))
        records[6] = self.records[6]
        e5, r5 = binding.writes(self.x, records, self.ids, self.dev)
        np.testing.assert_array_equal(e5, e)
        np.testing.assert_array_equal(r5, r)

    def test_all_readouts_and_dimensions(self):
        e, r = binding.writes(self.x, self.records, self.ids, self.dev)
        # Distinct lengths distinguish joint normalization from concatenating
        # two separately normalized vectors.
        r = 3 * r
        expected = [_reference(self.h[:, i], e[i], r[i]) for i in range(len(e))]
        result = binding.features(self.h, e, r)
        self.assertEqual(len(result), 10)
        for j, actual in enumerate(result):
            with self.subTest(arm=j):
                wanted = np.stack([row[j] for row in expected])
                self.assertEqual(actual.shape, wanted.shape)
                np.testing.assert_allclose(actual, wanted, atol=1e-12, rtol=0)

    def test_ablating_either_channel_removes_interaction(self):
        e, r = binding.writes(self.x, self.records, self.ids, self.dev)
        d = self.x.shape[1]
        for remove_episode in (False, True):
            h = self.h.copy()
            off, remaining = (2, 3) if remove_episode else (3, 2)
            for k in (0, 4):
                h[k + off] = h[k]
                h[k + 1] = h[k + remaining]
            zero = np.zeros_like(e)
            arms = binding.features(
                h, zero if remove_episode else e, r if remove_episode else zero
            )
            np.testing.assert_array_equal(arms[0][:, :d], arms[1])
            for j in (0, 6, 7):
                np.testing.assert_array_equal(arms[j][:, d:], 0)
            np.testing.assert_array_equal(arms[9], 0)
            np.testing.assert_array_equal(arms[2], arms[5])

    def test_zero_query_zero_directions_and_zero_hidden_rows(self):
        self.x[0] = 0
        self.records[self.dev] = 2
        self.records[5] = 2
        self.records[7] = self.records[6]
        e, r = binding.writes(self.x, self.records, self.ids, self.dev)
        for row in (e[0], r[0], e[1], r[1]):
            np.testing.assert_array_equal(row, 0)
        self.assertGreater(np.linalg.norm(r[3]), 0)
        self.h[:, 0] = 0
        for arm in binding.features(self.h, e, r):
            self.assertTrue(np.isfinite(arm).all())
            np.testing.assert_array_equal(arm[0], 0)

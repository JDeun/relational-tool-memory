"""Endpoint invariants and unit-level aggregation for persistence checks."""

import unittest

import numpy as np
import rtm_link_persistence_score as scorer


class PersistenceTests(unittest.TestCase):
    def test_conditional(self):
        row = np.zeros((4, 2, 4, 2))
        row[:, :, 0, 0] = np.array([1, 0.5, 0.5, 0.5])[:, None]
        row[:, :, 1, 1] = np.array([0, 0.5, 0.125, 0])[:, None]
        row[:, :, 3, 0] = np.array([0, 0, 0.375, 0.5])[:, None]
        x = row / 2
        time, h = scorer.study.context(x)
        np.testing.assert_array_equal(h, [0, 1, 0.25, 0])
        p = np.array([0.0, 0.8, 0.6, 0.4])
        blends = scorer.study.blend(time, h, p)
        np.testing.assert_allclose(blends["active"], [0, 0.8, 0.24375, 0])
        np.testing.assert_allclose(blends["active"] + blends["expired"], p + time)

    def test_units(self):
        r = np.random.default_rng(1181).uniform(size=(2, 4, 8, 2, 64))
        stats = scorer.influence(r)
        blocks = r.reshape(64, 2, 64)
        leave = [np.delete(blocks, i, axis=0).mean() for i in range(64)]
        self.assertAlmostEqual(stats["minimum"], min(leave))
        self.assertAlmostEqual(stats["maximum"], max(leave))
        delta = np.broadcast_to(np.array([-0.25, 0.25]), (64, 2))
        out = scorer.compare({"a": 0.5 + delta, "b": np.full((64, 2), 0.501)}, "a")
        np.testing.assert_allclose(out["ci"], [0.001, 0.001])
        self.assertTrue(out["pass"])

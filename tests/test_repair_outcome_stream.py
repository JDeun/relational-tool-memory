"""Check simulated intervention timing and the mapping of repeated tickets."""

import unittest

import numpy as np
import rtm_repair_centered_traces as audit
import rtm_repair_outcome_stream as stream


class StreamTests(unittest.TestCase):
    def test_displays(self):
        ids = np.tile(np.arange(48), 15)[None, None]
        pairs = np.arange(48).reshape(2, 24).T
        mask = (np.arange(24) < 12)[None, None]
        a, b, c, d = stream.display(ids, pairs, mask)
        np.testing.assert_array_equal(ids, a)
        np.testing.assert_array_equal((a + 24) % 48, b)
        for window in (slice(240), slice(480, None)):
            for t in (c, d):
                np.testing.assert_array_equal(t[..., window], a[..., window])
        np.testing.assert_array_equal(c[..., 240:480], b[..., 240:480])
        np.testing.assert_array_equal(np.where((a % 24) < 12, c, a), d)
        self.assertEqual((d != a).sum(), 120)
        with self.assertRaises(ValueError):
            stream.display(ids, pairs, np.ones_like(mask))
        with self.assertRaises(ValueError):
            stream.display(ids, pairs * 0, mask)

    def test_unaudited_damage_is_private(self):
        rng = np.random.default_rng(123)
        dim = (2, 16, 720)
        data = {
            "offered": np.broadcast_to(np.arange(720) % 2 == 0, dim),
            "coin": rng.integers(2, size=dim, dtype=np.int8),
            "damage": rng.random((5, *dim, 2)) < 0.5,
            "observed": np.zeros((5, *dim, 2), int),
        }
        parts = np.array([[0.5, 0.25]])
        public = stream.inspect(data, parts)
        checks = public["selected"]
        replies = public["reply"]
        np.testing.assert_array_equal(checks < 0, replies < 0)
        estimates = audit.reconstruct(checks, replies) * 0.75
        np.testing.assert_allclose(
            np.stack([public["x"], public["y"]], axis=-1), estimates, rtol=0, atol=1e-12
        )
        data["damage"] ^= (~data["offered"][..., None]) | (
            data["coin"][..., None] != np.arange(2)
        )
        for k, v in stream.inspect(data, parts).items():
            np.testing.assert_array_equal(public[k], v)

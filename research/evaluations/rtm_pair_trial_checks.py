"""R820. Test chronological aggregation and paired uncertainty."""

import unittest

import numpy as np
import rtm_pair_trial as run


class Trial(unittest.TestCase):
    def test_blocks(self):
        truth = np.zeros((32, 1, 16))
        a = np.full((32, 4, 16), 0.5)
        b = np.ones_like(a)
        b[:, :, :8] = 0
        delta = run.interval({"a": a, "b": b}, truth, "a", "b")
        self.assertEqual(delta, {"blocks": [0.25] * 4, "gain": 0.25, "bounds": [0.25, 0.25]})
        b[:8, :, :8] = 1
        self.assertEqual(run.interval({"a": a, "b": b}, truth, "a", "b")["gain"], 0)

    def test_exchange(self):
        rng = np.random.default_rng(820)
        p = rng.uniform(size=(2, 4, 16, 4))
        z = rng.normal(size=p.shape)
        c = rng.uniform(size=(2, 4))
        raw = run.pilot.task.encode(p, z, c)
        swapped = raw.reshape(2, 4, 16, 2, 4, 2)[..., [0, 2, 1, 3], :].reshape(raw.shape)
        for a, b in zip(run.fit.bases(raw), run.fit.bases(swapped), strict=True):
            np.testing.assert_allclose(a, b)
        for a, b in zip(run.fit.bases(raw[:, :, :8]), run.fit.bases(raw), strict=True):
            np.testing.assert_array_equal(a, b[:, :, :8])

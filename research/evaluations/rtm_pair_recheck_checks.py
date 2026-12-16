"""R859. Budget symmetry, time visibility and no routing by index."""

import unittest

import numpy as np
import rtm_pair_recheck as policy


class Recheck(unittest.TestCase):
    def test_boundary(self):
        row = [-1, 2, 3, 2, 0, -1, 2, 2]
        scores = np.tile(row, (4, 4))
        w = policy.allocate(scores)
        np.testing.assert_array_equal(w, np.tile([0, 0.25, 1, 0.25, 0, 0, 0.25, 0.25], (4, 4)))
        np.testing.assert_array_equal(policy.allocate(np.zeros_like(scores)), np.full((4, 32), 0.25))
        self.assertEqual(w.sum(), 32)

    def test_future_blind(self):
        data = policy.read_data()
        x = np.array([s["x"] for s in data])
        hidden = x.copy()
        hidden[:, :, 2:, :] = np.nan
        hidden[:, :, :2, :8] = np.nan
        np.testing.assert_array_equal(policy.encode(x), policy.encode(hidden))
        r, off, on, _ = policy.temporal.trust.decode(x)
        scores = policy.direct_scores(policy.encode(x))
        np.testing.assert_array_equal(scores["crossing"], (r[:, :, 0] > 0.5) != (r[:, :, 1] > 0.5))
        np.testing.assert_allclose(scores["value"], (r * (1 - r) * (on - off) ** 2)[:, :, 1], rtol=0, atol=1e-12)

    def test_permutation(self):
        rng = np.random.default_rng(859)
        raw = policy.encode(np.array([s["x"] for s in policy.read_data()]))
        state = {k: rng.normal(size=raw.shape) for k in ("aligned", "random")}
        y = rng.normal(size=(4, 32, 1))
        original = policy.select(raw, state, y)
        ids = np.arange(32).reshape(4, 8)[:, rng.permutation(8)].ravel()

        def permute(data):
            return np.concatenate([data[:4], data[4:, ids]])

        changed = policy.select(permute(raw), {k: permute(v) for k, v in state.items()}, y)
        for k, v in original.items():
            np.testing.assert_array_equal(v[:, ids], changed[k])

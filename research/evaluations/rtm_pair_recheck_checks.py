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


class Balanced(unittest.TestCase):
    def test_all_assignments(self):
        import rtm_pair_balanced as panel

        self.assertEqual(panel.ASSIGN.shape, (40320, 8))
        np.testing.assert_array_equal(panel.conditional(np.ones((8, 8))), np.full((8, 8), 0.25))
        rng = np.random.default_rng(860)
        scores = rng.integers(0, 5, size=(8, 8))
        delta = rng.normal(size=(8, 8))
        p = panel.conditional(scores)
        # Independent order-statistic identity: if the top is unique, split
        # the remaining slot over all second-place ties. Otherwise split both.
        x = scores[panel.SLOTS, panel.ASSIGN]
        high = x == x.max(-1, keepdims=True)
        n = high.sum(-1, keepdims=True)
        second = np.where(high, -1, x).max(-1, keepdims=True)
        tied = x == second
        w = np.where(n >= 2, 2 * high / n, high + tied / np.maximum(1, tied.sum(-1, keepdims=True)))
        self.assertAlmostEqual(float((w * delta[panel.SLOTS, panel.ASSIGN]).mean()), float((p * delta).mean()))
        order = rng.permutation(8)
        np.testing.assert_allclose(panel.conditional(scores[order]), p[order], rtol=0, atol=1e-12)

    def test_input_visibility(self):
        import rtm_pair_balanced as panel

        rng = np.random.default_rng(860)
        x = rng.dirichlet(np.ones(8), size=(32, 4, 8, 2)).reshape(32, 4, 8, 16) / 2
        flags = rng.integers(2, size=(32, 4, 2)).astype(bool)
        before, after = panel.design(x, flags)
        x[:, :, 2:] = np.nan
        np.testing.assert_array_equal(panel.design(x, flags), [before, after])
        for i in (0, 1):
            changed = flags.copy()
            changed[..., 1 - i] ^= True
            first, last = panel.design(x, changed)
            np.testing.assert_array_equal(before, first)
            np.testing.assert_array_equal(after.reshape(32, 4, 2, 16)[:, :, i], last.reshape(32, 4, 2, 16)[:, :, i])

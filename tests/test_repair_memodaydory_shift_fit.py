"""Synthetic verification of transition targets and conditional layer-25 routing."""

import unittest

import numpy as np
from rtm_repair_memodaydory_shift_fit import fit
from rtm_repair_memodaydory_shift_signal import SITES, features, propose, scalar


def norm(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(length != 0, length, 1.0)


def primal(x, y):
    return np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y)


def heads(width):
    n = 5 * width + 1
    return {
        "read": np.zeros((len(SITES), width)),
        "g": np.zeros(n),
        "ma": np.zeros((n, 2)),
        "d": np.zeros(n),
    }


class ShiftFitTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(988276)
        self.states = self.rng.normal(size=(7, 8, 16, 4)).astype(np.float32)
        self.states[:, 0, 0] = 0
        self.y = self.rng.random((8, 16)) > 0.35

    def test_independent_primal_and_transition_targets(self):
        fitted = fit(self.states, self.y)
        y = np.where(self.y, 1.0, -1.0)
        # Equal total class loss requires scaling the targets as well as the rows.
        counts = np.where(self.y, self.y.sum(), (~self.y).sum())
        scales = np.sqrt(self.y.size / (2.0 * counts)).reshape(-1)
        for i, block in enumerate(self.states):
            x = norm(block.astype(float).reshape(-1, 4))
            w = primal(x * scales[:, None], y.ravel() * scales)
            np.testing.assert_allclose(fitted["read"][i], w, rtol=1e-11, atol=1e-12)

        h = self.states[SITES.index(25)]
        p, x = (norm(z.astype(float).reshape(-1, 4)) for z in (h[:, :8], h[:, 8:]))
        change = norm(x - p)
        e = y[:, :8].reshape(-1, 1)
        values = np.hstack([x, p, change, np.abs(change), e, e * change])
        target = y[:, 8:].ravel()
        a, b = values[::2], values[1::2]
        m = (target[::2] + target[1::2]) / 2
        d = (target[::2] - target[1::2]) / 2
        expected = {
            "g": primal(values, target),
            "ma": primal((a + b) / 2, np.stack([m, abs(d)], axis=1)),
            "d": primal(np.vstack([a - b, b - a]) / 2, np.concatenate([d, -d])),
        }
        for name, w in expected.items():
            np.testing.assert_allclose(fitted[name], w, rtol=1e-11, atol=1e-12)

    def test_swapping_settings_and_inverting_outcomes(self):
        fitted = fit(self.states, self.y)
        swap = np.arange(16) ^ 1
        swapped = fit(self.states[:, :, swap], self.y[:, swap])
        for name, v in fitted.items():
            np.testing.assert_allclose(v, swapped[name], rtol=1e-11, atol=1e-12)

        p, h = self.states[SITES.index(25), 0].reshape(2, 8, -1)
        e = np.where(self.y[0, :8], 1, -1)
        s = propose(p, h, e, fitted)
        perm = np.arange(8) ^ 1
        other = propose(p[perm], h[perm], e[perm], fitted)
        for k, v in s.items():
            np.testing.assert_allclose(other[k], v[perm], rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(other["d"], -s["d"])
        for k in ("m", "a"):
            np.testing.assert_array_equal(other[k], s[k])
        # Flip both the stored evidence and the fitted training outcomes.
        inv = propose(p, h, -e, fit(self.states, ~self.y))
        for k, v in s.items():
            opposite = k in ("g", "m", "d", "b", "t", "u", "target", "gain")
            np.testing.assert_allclose(
                inv[k], -v if opposite else v, rtol=1e-11, atol=1e-12
            )

    def test_trust_weakening_and_length_limit(self):
        h = np.diag(np.arange(1, 9, dtype=np.float32))
        p = h.copy()
        e = np.array([1, -1, 1, -1, -1, -1, 1, -1])
        w = heads(8)
        i = SITES.index(25)
        w["read"][i] = [1, -1, -1, 1, 1, 1, 1, -1]
        w["g"][:8] = [1, -1, 1, 0, 0.99, -1, -2, 2]
        w["ma"][:8, 0] = [0, 0, -2, -2, 1, 1, 0, 0]
        w["ma"][:8, 1] = [2, 2, -1, -1, 0, 0, 1, 1]
        w["d"][:8] = [1, -1, 0, 0, 0, 0, -2, 2]
        s = propose(p, h, e, w)
        np.testing.assert_array_equal(
            s["selected"], [False, False, True, True, True, True, True, True]
        )
        np.testing.assert_array_equal(
            s["strong"], [True, True, False, False, True, False, True, True]
        )
        np.testing.assert_array_equal(s["a"], [1, 1, 0, 0, 0, 0, 1, 1])
        np.testing.assert_array_equal(s["b"], [1, -1, -2, -2, 1, 1, -2, 2])
        np.testing.assert_allclose(s["target"], [1, -1, -0.75, 0, 0.995, 0.5, -2, 2])
        np.testing.assert_array_equal(s["delta"][:2], 0)
        size = np.linalg.norm(h.astype(float), axis=1)
        radius = np.linalg.norm(s["delta"].astype(float), axis=1) / size
        self.assertTrue((radius <= 0.05 + 1e-8).all())
        np.testing.assert_allclose(radius[[2, 3, 5, 6, 7]], 0.05, atol=1e-8)
        # The unconstrained linear target uses the original length.
        unscaled = s["delta"][4].astype(float) / size[4]
        np.testing.assert_allclose(unscaled, (-0.005 / 8) * w["read"][i], atol=1e-10)
        self.assertAlmostEqual(s["u"][4] + unscaled @ w["read"][i], s["target"][4])
        direct = scalar(h, h, e, s, w)
        for name in ("immediate", "virtual", "output", "late", "rawOutput"):
            np.testing.assert_array_equal(direct[name][:2], e[:2] > 0)

    def test_question_isolation_and_no_mutation(self):
        fitted = fit(self.states, self.y)
        p, h = self.states[SITES.index(25), 2].reshape(2, 8, -1).copy()
        late = self.states[SITES.index(31), 2, 8:].copy()
        e = np.where(self.y[2, :8], 1, -1)
        original = [a.copy() for a in (p, h, e, late)]
        s = propose(p, h, e, fitted)
        b = scalar(h, late, e, s, fitted)
        for before, after in zip(original, (p, h, e, late), strict=True):
            np.testing.assert_array_equal(before, after)
        for pair in range(4):
            unchanged = np.arange(8) // 2 != pair
            p[~unchanged] *= -1
            h[~unchanged] = 0
            late[~unchanged] *= -1
            e[~unchanged] *= -1
            out = propose(p, h, e, fitted)
            current = scalar(h, late, e, out, fitted)
            for old, new in ((s, out), (b, current)):
                for key, v in old.items():
                    np.testing.assert_array_equal(new[key][unchanged], v[unchanged])
            np.testing.assert_array_equal(out["delta"][~unchanged], 0)
            p, h, e, late = [a.copy() for a in original]

    def test_zero_read_and_malformed_evidence(self):
        p, h = self.states[0, 0].reshape(2, 8, -1)
        e = np.ones(8)
        w = heads(4)
        w["g"][:4] = 1.0
        s = propose(p, h, e, w)
        self.assertTrue(s["selected"].all())
        np.testing.assert_array_equal(s["gain"], 0.0)
        np.testing.assert_array_equal(s["delta"], 0.0)
        with self.assertRaises(ValueError):
            features(p, h, e * 0)
        with self.assertRaises(ValueError):
            features(p[:-1], h[:-1], e[:-1])

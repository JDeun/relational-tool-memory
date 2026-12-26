"""Synthetic checks of temporal alignment and randomized feedback isolation."""

import unittest

import numpy as np
import rtm_repair_outcome_policy as policy


def single_path(p, ticket, q, x, y, action, bit):
    shared = np.full(3, 1 / 3)
    constant = shared.copy()
    local = np.tile(shared, (48, 1))
    small = np.array([0.5, 0.0, 0.5])
    choice, trust = [], []
    for j, h, a, b, act, result in zip(ticket, q, x, y, action, bit, strict=True):
        trust.append(shared.copy())
        r = np.array([p[j], 1 - p[j], h])
        priors = [shared, constant, [1, 0, 0], [0, 0, 1], [1 / 3] * 3, small, local[j]]
        row = []
        for mass in priors:
            w = np.dot(mass, r)
            margin = w * a - (1 - w) * b
            row.append(0 if abs(margin) <= 1e-12 else np.sign(margin))
        choice.append(row)
        good = r * (0.61375 + 0.21375 * act * a) + (1 - r) * (
            0.61375 - 0.21375 * act * b
        )
        likelihood = good if result else 1 - good
        for mass in (shared, constant, small, local[j]):
            mass *= likelihood
            mass /= mass.sum()
            if mass is not constant:
                mass *= 63 / 64
                if mass is small:
                    mass[::2] += 1 / 128
                else:
                    mass += 1 / 192
    return np.asarray(choice).T, np.asarray(trust)


def synthetic(steps):
    rng = np.random.default_rng(66)
    shape = (2, 2, steps)
    return (
        rng.random(48),
        rng.integers(4, size=shape),
        rng.random((3, *shape)),
        rng.uniform(-1, 1, (2, *shape)),
        rng.uniform(-1, 1, (2, *shape)),
        rng.choice([-1, 1], size=shape),
        rng.integers(2, size=(3, *shape)),
    )


class OutcomePolicyTests(unittest.TestCase):
    def test_scalar_and_no_current_reply(self):
        p, ticket, q, x, y, a, b = synthetic(40)
        choices, trust = policy.play(p, ticket, q, x, y, a, b)
        for s, d, g, path in np.ndindex(3, 2, 2, 2):
            i = (g, path)
            cs, ts = single_path(p, ticket[i], q[s][i], x[d][i], y[d][i], a[i], b[s][i])
            np.testing.assert_array_equal(choices[:, s, d, g, path], cs)
            np.testing.assert_allclose(trust[s, d, g, path], ts, atol=1e-13, rtol=0)
        b[..., 13:] ^= 1
        corrupted, after = policy.play(p, ticket, q, x, y, a, b)
        np.testing.assert_array_equal(choices[..., :14], corrupted[..., :14])
        np.testing.assert_array_equal(choices[2:5], corrupted[2:5])
        np.testing.assert_array_equal(trust[..., :14, :], after[..., :14, :])
        self.assertFalse(np.array_equal(trust, after))

    def test_per_request_clock(self):
        # The first observation is positive. The next 150 observations
        # belong to a different request and cannot affect its own clock.
        t = np.zeros((1, 1, 152), int)
        t[..., 1:-1] = 1
        p = np.ones(48)
        q = np.full((1, *t.shape), 0.5)
        x = np.ones_like(q)
        a = np.ones_like(t)
        b = np.zeros_like(q, int)
        b[..., 0] = 1
        choice, _ = policy.play(p, t, q, x, x, a, b)
        short, _ = policy.play(
            p,
            t[..., ::151],
            q[..., ::151],
            x[..., ::151],
            x[..., ::151],
            a[..., ::151],
            b[..., ::151],
        )
        np.testing.assert_array_equal(choice[6, ..., ::151], short[6])
        np.testing.assert_array_equal(choice[6, ..., -1], 1)
        np.testing.assert_array_equal(choice[0, ..., -1], -1)
        np.testing.assert_array_equal(choice[6, ..., 1], 0)

    def test_cumulative_recovery_and_tie(self):
        t = np.zeros((1, 1, 720), int)
        p = np.ones(48)
        q = np.ones((1, *t.shape))
        a = np.ones_like(t)
        a[..., :360] = -1
        b = np.zeros_like(q, int)
        choice, trust = policy.play(p, t, q, q, q, a, b)
        np.testing.assert_array_equal(choice[1, ..., 360], 1)
        np.testing.assert_array_equal(choice[0, ..., -1], -1)
        self.assertTrue((trust >= 1 / 192).all())
        np.testing.assert_allclose(trust.sum(-1), 1, atol=1e-14, rtol=0)
        np.testing.assert_array_equal(
            policy.signs(np.array([-2, -1, 0, 1, 2]) * 1e-12), [-1, 0, 0, 0, 1]
        )

    def test_full_shape_and_restore(self):
        rng = np.random.default_rng(177)
        t = (2, 2, 16, 720)
        stream = {
            "ticket": rng.integers(48, size=t),
            "x": rng.uniform(-1, 1, (2, *t)),
            "y": rng.uniform(-1, 1, (2, *t)),
            "q": rng.random((2, 2, 4, *t[1:])),
            "action": rng.choice([-1, 1], size=t),
            "bit": rng.integers(2, size=(2, 4, *t[1:]), dtype=np.int8),
        }
        original = stream["bit"].copy()
        out = policy.predict(rng.random((2, 48)), stream)
        np.testing.assert_array_equal(stream["bit"], original)
        self.assertEqual(out["choice"].shape, (2, 2, 7, 4, 2, 2, 16, 720))
        self.assertEqual(out["trust"].shape, (2, 2, 4, 2, 2, 16, 720, 3))
        self.assertTrue(out["restored"].all())
        np.testing.assert_array_equal(out["choice"], out["fixedChoice"])
        self.assertFalse(np.array_equal(out["choice"], out["badChoice"]))

    def test_invalid(self):
        args = synthetic(4)
        args[1][0, 0, 1] = -1
        with self.assertRaises(ValueError):
            policy.play(*args)

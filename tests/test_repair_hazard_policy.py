"""Synthetic checks of the mixture on the joint 4-by-3 state distribution."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_hazard_policy as policy


def synthetic(steps):
    rng = np.random.default_rng(303)
    shape = (2, 2, steps)
    return (
        rng.random(48),
        rng.integers(48, size=shape, dtype=np.int8),
        rng.random((5, *shape)),
        rng.uniform(-1, 1, (2, *shape)),
        rng.uniform(-1, 1, (2, *shape)),
        rng.choice([-1, 1], size=shape),
        rng.integers(2, size=(5, *shape)),
        rng.integers(8, size=shape, dtype=np.int8),
    )


def reference(p, ticket, q, x, y, action, bit):
    joint = np.full((4, 3), 1 / 12)
    rates = np.array([0.0, 1 / 1024, 1 / 256, 1 / 64])
    weights, trust, choices = [], [], []
    for i, h, a, b, act, z in zip(ticket, q, x, y, action, bit, strict=True):
        w = joint.sum(1)
        estimates = joint / w[:, None]
        weights.append(w)
        trust.append(joint.sum(0))
        priorities = np.array([p[i], 1 - p[i], h])
        proportions = np.vstack([trust[-1], estimates.mean(0), estimates]) @ priorities
        margin = proportions * a - (1 - proportions) * b
        choices.append(np.where(abs(margin) <= 1e-12, 0, np.sign(margin)))
        good = priorities * (0.61375 + 0.21375 * act * a) + (1 - priorities) * (
            0.61375 - 0.21375 * act * b
        )
        joint *= good if z else 1 - good
        joint /= joint.sum()
        for j, hazard in enumerate(rates):
            transition = (1 - hazard) * np.eye(3) + hazard / 3
            joint[j] = joint[j] @ transition
    return np.array(choices).T, np.array(weights), np.array(trust)


class TestHazards(unittest.TestCase):
    def test_joint_likelihood_and_controls(self):
        args = synthetic(35)
        p, ticket, q, x, y, action, bit, _ = args
        choice, weights, trust = policy.play(*args)
        old = policy.previous.play(*args[:-1])[0]
        np.testing.assert_array_equal(
            choice[[2, 5, 6, 7, 8, 9]], old[[1, 0, 2, 3, 5, 6]]
        )
        self.assertEqual(weights.dtype, np.float64)
        self.assertEqual(trust.dtype, np.float64)
        for s, d, g, path in np.ndindex(5, 2, 2, 2):
            i = (g, path)
            decisions, w, t = reference(
                p, ticket[i], q[s][i], x[d][i], y[d][i], action[i], bit[s][i]
            )
            np.testing.assert_array_equal(choice[:6, s, d, g, path], decisions)
            np.testing.assert_allclose(weights[s, d, g, path], w, rtol=0, atol=1e-13)
            np.testing.assert_allclose(trust[s, d, g, path], t, rtol=0, atol=1e-13)
        e = p[ticket] * q + (1 - p[ticket]) * (1 - q)
        r = e * p[ticket] + (1 - e) * (1 - p[ticket])
        np.testing.assert_array_equal(
            choice[10], np.sign(r[:, None] * x - (1 - r[:, None]) * y)
        )

    def test_first_observation_per_pair(self):
        ids = np.array([47, 47, 47, 47, 35, 47, 47, 47], np.int8)[None, None]
        style = np.array([7, 0, 7, 0, 7, 7, 7, 0], np.int8)[None, None]
        q = np.array([0.25, 0.75, 0.75, 0.75, 0.75, 0.25, np.nextafter(0.25, 1), 0.25])[
            None, None, None
        ]
        p = np.full(48, 0.85)
        a = np.ones_like(ids)
        bit = np.zeros(q.shape, int)
        x = np.ones_like(q)
        choice = policy.play(p, ids, q, x, x, a, bit, style)[0]
        np.testing.assert_array_equal(choice[11].ravel(), [1, 1, -1, 1, 1, 1, -1, -1])
        style[..., 1] = 8
        with self.assertRaises(ValueError):
            policy.repeat(ids, style, q)

    def test_delayed_and_isolated_outcomes(self):
        args = synthetic(60)
        choice, hazard, trust = policy.play(*args)
        np.testing.assert_array_equal(hazard[..., :2, :], 0.25)
        args[6][2, 1, 1, 13:] ^= 1
        bad, h, t = policy.play(*args)
        np.testing.assert_array_equal(bad[..., :14], choice[..., :14])
        np.testing.assert_array_equal(bad[[6, 7, 10, 11]], choice[[6, 7, 10, 11]])
        for a, b in ((hazard, h), (trust, t)):
            np.testing.assert_array_equal(a[..., :14, :], b[..., :14, :])
            np.testing.assert_array_equal(a[:2], b[:2])
            np.testing.assert_array_equal(a[2, :, 0], b[2, :, 0])
            self.assertGreater(abs(a - b).max(), 1e-7)

    def test_full_synthetic_report(self):
        t = (2, 2, 16, 720)
        rng = np.random.default_rng(751)
        stream = {
            "ticket": rng.integers(48, size=t, dtype=np.int8),
            "style": rng.integers(8, size=t, dtype=np.int8),
            "q": rng.random((2, 2, 5, 2, 16, 720)),
            "x": rng.uniform(-1, 1, (2, *t)),
            "y": rng.uniform(-1, 1, (2, *t)),
            "action": rng.choice([-1, 1], size=t),
            "bit": rng.integers(2, size=(2, 5, 2, 16, 720), dtype=np.int8),
            "extra": None,
        }
        saved = stream["bit"].copy()
        packets = {6806: {"p": rng.random((2, 48))}, 6812: stream}
        with (
            patch.object(policy, "PINS", {n: n for n in packets}),
            patch.object(policy.io, "load", side_effect=lambda path, key: packets[key]),
        ):
            meta, out = policy.report()
        self.assertEqual(meta["run"], 6813)
        np.testing.assert_array_equal(stream["bit"], saved)
        self.assertEqual(out["choice"].shape, (2, 2, 12, 5, 2, 2, 16, 720))
        self.assertEqual(out["restored"].shape, (2, 2, 5, 2, 2, 16))
        self.assertTrue(out["restored"].all())
        np.testing.assert_array_equal(out["choice"], out["fixedChoice"])
        self.assertFalse(np.array_equal(out["choice"], out["badChoice"]))
        for name, k in (("hazard", 4), ("trust", 3)):
            a = out[name]
            self.assertEqual(a.shape, (2, 2, 5, 2, 2, 16, 720, k))
            self.assertEqual(a.dtype, np.float32)
            np.testing.assert_allclose(a.sum(-1, dtype=float), 1, atol=1e-7, rtol=0)

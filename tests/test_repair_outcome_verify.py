"""Synthetic replay checks for task sharing, likelihood products and delay."""

import unittest

import numpy as np
import rtm_repair_outcome_policy as original
import rtm_repair_outcome_verify as audit


def mock_inputs(n=720):
    rng = np.random.default_rng(681001)
    shape = (1, 2, n)
    ticket = rng.integers(0, 5, size=shape)
    action = rng.choice([-1, 1], size=shape)
    bit = rng.integers(0, 2, size=(3, *shape))
    q = rng.random(size=(2, 3, *shape))
    p = rng.random(size=(2, 48))
    x, y = rng.uniform(-1, 1, size=(2, 2, *shape))
    return p, ticket, q, x, y, action, bit


def constant_inputs(n):
    shape = (1, 1, n)
    p = np.array([[1.0, 1.0]])
    ticket = np.zeros(shape, int)
    q = np.full((1, 1, *shape), 0.5)
    signal = np.ones((1, *shape))
    action = np.ones(shape, int)
    bit = np.ones((1, *shape), int)
    return p, ticket, q, signal, signal, action, bit


class TestOutcomeVerify(unittest.TestCase):
    def test_preceding_feedback_only(self):
        p, ticket, q, x, y, action, bit = constant_inputs(4)
        ticket[..., 1:3] = 1
        bit[..., 1:3] = 0
        c, w = audit.replay(p, ticket, q, x, y, action, bit)
        c = c[0, :, 0, 0, 0, 0]
        np.testing.assert_array_equal(c[:, 0], [0, 0, 1, 0, 0, 1, 0])
        np.testing.assert_array_equal(c[6], [0, 0, -1, 1])
        self.assertEqual(c[0, 1], 1)
        self.assertEqual(c[0, 3], -1)
        expected = np.array([0.8275, 0.4, 0.61375])
        expected = (63 * expected / expected.sum() + 1 / 3) / 64
        np.testing.assert_allclose(w[0, 0, 0, 0, 0, 1], expected, rtol=0, atol=1e-15)

    def test_all_readers_and_corrections(self):
        p, ticket, q, x, y, action, bit = mock_inputs()
        stream = {
            "ticket": ticket,
            "q": q,
            "x": x,
            "y": y,
            "action": action,
            "bit": bit,
        }
        wrong = bit.copy()
        wrong[..., 289] ^= 1
        pairs = [original.play(p[j], ticket, q[j], x, y, action, bit) for j in (0, 1)]
        choice, trust = [np.stack(z) for z in zip(*pairs, strict=True)]
        bad = np.stack(
            [original.play(p[j], ticket, q[j], x, y, action, wrong)[0] for j in (0, 1)]
        )
        policy = {
            "choice": choice,
            "fixedChoice": choice.copy(),
            "badChoice": bad,
            "trust": trust.astype(np.float32),
        }
        edge = np.linspace(-1, 1, bit.size).reshape(bit.shape)
        rate = 0.61375 + 0.21375 * choice * edge[None, None, :, None]
        score = {"edge": edge, "path": rate.reshape(*rate.shape[:-1], 3, 240).mean(-1)}
        report = audit.check(p, stream, policy, score)
        self.assertTrue(report["restored"].all())
        self.assertLess(report["trustError"].max(), 1e-7)
        self.assertLess(report["pathError"].max(), 1e-12)
        self.assertGreater(report["changed"].sum(), 0)
        self.assertEqual(report["changed"][:, 2:5].sum(), 0)
        policy["fixedChoice"].flat[-1] = 1 if choice.flat[-1] != 1 else -1
        with self.assertRaises(AssertionError):
            audit.check(p, stream, policy, score)

    def test_undiscounted_recovery_and_tie(self):
        p, ticket, q, x, y, action, bit = constant_inputs(2402)
        q.fill(1.0)
        action[..., 1200:] = -1
        c, _ = audit.replay(p, ticket, q, x, y, action, bit)
        self.assertEqual(c[0, 1, 0, 0, 0, 0, 1200], 1)
        self.assertEqual(c[0, 1, 0, 0, 0, 0, 2401], -1)
        self.assertEqual(c[0, 1, 0, 0, 0, 0, 2400], 1)

    def test_tie_and_periods(self):
        p, ticket, q, x, y, action, bit = constant_inputs(3)
        p.fill(1.0)
        x = np.full_like(x, 1e-12)
        c, _ = audit.replay(p, ticket, q, x, y, action, bit)
        self.assertFalse(c[0, 2].any())
        chosen = np.repeat(np.array([1, 0, -1]), 240).reshape((1,) * 6 + (720,))
        result = audit.periods(chosen, np.ones((1, 1, 1, 720)))
        np.testing.assert_allclose(
            result.ravel(), [0.8275, 0.61375, 0.4], rtol=0, atol=1e-15
        )

    def test_reject_invalid_bits_and_utilities(self):
        args = mock_inputs(4)
        args[-1].flat[0] = -1
        with self.assertRaises(ValueError):
            audit.replay(*args)
        with self.assertRaises(ValueError):
            audit.periods(np.zeros((1,) * 6 + (720,)), np.full((1, 1, 1, 720), 2.0))

"""Synthetic tests for the causal replacement, swap and sign controls."""

import unittest
from itertools import product

import numpy as np
import rtm_repair_rebind_predict as model

SETTING = (0.5, 1.5, 96)
START = np.array([0.90, 0.05, 0.05])


def step(prior, likelihood, bit):
    if bit >= 0:
        prior = prior * (likelihood if bit else 1.0 - likelihood)
        prior = prior / prior.sum()
    return prior


def scalar(values, focus, selected, reply):
    """One path, one model, no shared state, including the independent filter."""
    grid = np.arange(1, 40, 2) / 40
    start = np.sqrt((1 - grid) / grid)
    start /= start.sum()
    source = [start.copy(), start.copy()]
    related, marginal = START.copy(), START.copy()
    probabilities, actions = [], []
    for (x, y), q, k, r in zip(values, focus, selected, reply, strict=True):
        probabilities.append(related)
        n, s, _ = related
        m = marginal[0]
        dx, dy = [1 - 2 * (w @ grid) for w in source]
        mismatch = x * y < 0
        sign = n - s if mismatch else n + s
        candidates = [
            (x, y),
            (dx * x, dy * y),
            (m * x, m * y),
            (n * x, n * y),
            (sign * x, sign * y),
            (n * x + s * y, n * y + s * x),
        ]
        actions.append([np.sign(q * a - (1 - q) * b) for a, b in candidates])
        likelihood = np.array([0.03, 0.97 if mismatch else 0.03, 0.50])
        related = (95 * step(related, likelihood, r) + START) / 96
        marginal = (95 * step(marginal, np.array([0.03, 0.50, 0.50]), r) + START) / 96
        for j in range(2):
            source[j] = (95 * step(source[j], grid, r if k == j else -1) + start) / 96
    return np.stack(probabilities), np.array(actions).T


def fixture():
    rng = np.random.default_rng(671001)
    channel = np.array([0.8, -0.12, -0.85, 0.35, 0.11, -0.32])
    q = rng.uniform(0.1, 0.9, (2, 48))
    ticket = rng.integers(48, size=(2, 3, 32))
    observed = rng.integers(len(channel), size=(*ticket.shape, 2))
    selected = (
        np.broadcast_to(np.tile([0, -1, -1, 1], 8), ticket.shape).copy().astype(np.int8)
    )
    x = channel[observed]
    swapped = x[..., 0] * x[..., 1] < 0
    replace = rng.integers(2, size=ticket.shape)
    mixed = np.where(rng.random(ticket.shape) < 0.70, swapped, replace)
    bits = np.stack([np.zeros_like(swapped), swapped, replace, mixed, swapped])
    reply = np.where(selected >= 0, bits, -1).astype(np.int8)
    return channel, q, observed, ticket, selected, reply


class RebindTest(unittest.TestCase):
    def test_invalid_trace_or_unpaid_disclosure(self):
        d = np.array([True, False])
        r = np.array([0, -1])
        for mismatch, bits in (
            (d[:1], r),
            (d[:0], r[:0]),
            (d.astype(int), r),
            (d, r.astype(float)),
            (d, np.array([2, -1])),
        ):
            self.assertRaises(ValueError, model.posterior, mismatch, bits)
        args = fixture()
        args[-1][0, 0, 0, 1] = 1
        self.assertRaises(ValueError, model.predict, *args, SETTING)
        args[-1][0, 0, 0, 1] = -1
        args[3][0, 0, 0] = 48
        self.assertRaises(ValueError, model.predict, *args, SETTING)

    def test_only_the_observed_sign_relationship_updates_beliefs(self):
        channel, q, obs, ticket, selected, reply = fixture()
        before = model.predict(channel, q, obs, ticket, selected, reply, SETTING)
        after = model.predict(
            -np.sign(channel), 1 - q, obs, 47 - ticket, selected, reply, SETTING
        )
        for key in ("prob", "marginal", "independent"):
            np.testing.assert_array_equal(before[key], after[key])
        swapped = model.predict(
            channel, q, obs[..., ::-1], ticket, selected, reply, SETTING
        )
        np.testing.assert_array_equal(swapped["prob"], before["prob"])
        self.assertTrue((swapped["action"] != before["action"]).any())

    def test_hypotheses_known_likelihoods_and_unchecked_forgetting(self):
        for d, r, relational in product((False, True), (0, 1), (False, True)):
            with self.subTest(mismatch=d, reply=r, relational=relational):
                disagree = np.array([d, not d, d, d])
                bits = np.array([r, -1, -1, 1], np.int8)
                expected = [0.03, (0.97 if d else 0.03) if relational else 0.5, 0.5]
                posterior = step(START, np.asarray(expected), r)
                truth = START + (95 / 96) ** np.arange(1, 4)[:, None] * (
                    posterior - START
                )
                result = model.posterior(disagree, bits, relational=relational)
                self.assertEqual(result.shape, (4, 3))
                np.testing.assert_allclose(
                    result, np.vstack([START, truth]), atol=1e-14, rtol=0
                )
                if not relational:
                    np.testing.assert_allclose(
                        result[:, 1], result[:, 2], atol=1e-14, rtol=0
                    )

    def test_all_six_readers_and_indistinguishable_worlds(self):
        args = fixture()
        channel, q, obs, ticket, selected, reply = args
        z = model.predict(*args, SETTING)
        self.assertEqual(z["prob"].shape, (5, 2, 3, 32, 3))
        self.assertEqual(z["action"].shape, (2, 6, 5, 2, 3, 32))
        np.testing.assert_array_equal(z["action"][:, :, 1], z["action"][:, :, 4])
        np.testing.assert_array_equal(z["prob"][1], z["prob"][4])
        np.testing.assert_allclose(z["prob"].sum(-1), 1.0, atol=1e-14, rtol=0)
        self.assertTrue((z["prob"] >= 0).all())
        for j, w, g, p in np.ndindex(2, 5, 2, 3):
            probability, actions = scalar(
                channel[obs[g, p]], q[j, ticket[g, p]], selected[g, p], reply[w, g, p]
            )
            np.testing.assert_allclose(
                z["prob"][w, g, p], probability, atol=2e-14, rtol=0
            )
            np.testing.assert_array_equal(z["action"][j, :, w, g, p], actions)
        # A positive scalar on both channels cannot alter their signed vote.
        for i in (2, 3):
            np.testing.assert_array_equal(z["action"][:, 0], z["action"][:, i])
        # Equal observed bits need not imply equal candidate actions.
        self.assertTrue((z["action"][:, 4, 1] != z["action"][:, 5, 1]).any())

    def test_current_and_future_answers_are_hidden_and_paths_isolated(self):
        args = fixture()
        reply = args[-1]
        before = model.predict(*args, SETTING)
        t = 12
        self.assertEqual(args[-2][1, 2, t], 0)
        reply[2, 1, 2, t] ^= 1
        reply[2, 1, 2, t + 1 :] ^= reply[2, 1, 2, t + 1 :] >= 0
        after = model.predict(*args, SETTING)
        np.testing.assert_array_equal(
            before["prob"][..., : t + 1, :], after["prob"][..., : t + 1, :]
        )
        np.testing.assert_array_equal(
            before["action"][..., : t + 1], after["action"][..., : t + 1]
        )
        self.assertGreater(
            np.max(abs(before["prob"][2, 1, 2, t + 1] - after["prob"][2, 1, 2, t + 1])),
            1e-4,
        )
        rest = np.ones((5, 2, 3), bool)
        rest[2, 1, 2] = False
        np.testing.assert_array_equal(before["prob"][rest], after["prob"][rest])
        np.testing.assert_array_equal(
            before["action"][:, :, rest], after["action"][:, :, rest]
        )

    def test_unpaid_and_marginal_ignore_mismatch(self):
        rng = np.random.default_rng(6709)
        d = rng.random((2, 3, 21)) < 0.5
        reply = rng.integers(-1, 2, size=d.shape, dtype=np.int8)
        np.testing.assert_array_equal(
            model.posterior(d, reply), model.posterior(d ^ (reply < 0), reply)
        )
        np.testing.assert_array_equal(
            model.posterior(d, reply, relational=False),
            model.posterior(~d, reply, relational=False),
        )

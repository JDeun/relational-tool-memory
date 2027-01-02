"""Independent synthetic tests for delayed, single-bit question selection."""

import unittest
from math import log

import numpy as np
import rtm_repair_bitprobe_predict as model

START = np.array([0.90, 0.025, 0.05, 0.025])


def information(p, likelihood):
    """Enumerate state and answer pairs instead of subtracting entropies."""
    joint = p[:, None] * np.stack([1 - likelihood, likelihood], axis=1)
    response = joint.sum(0)
    return sum(
        joint[i, b] * log(joint[i, b] / (p[i] * response[b]))
        for i, b in np.ndindex(4, 2)
    )


def reference(values, focus, source, potential, high, method):
    p = START.copy()
    paid = 0
    probs, choices, questions, answers = [], [], [], []
    for (x, y), q, k, bits in zip(values, focus, source, potential, strict=True):
        probs.append(p)
        different = (x < 0) != (y < 0)
        bins = (abs(x) >= 0.6, abs(y) >= 0.6)
        split = bins[0] != bins[1]
        n, s, _, m = p
        w = n - m if different else n + m
        choices.append(np.sign(q * (w * x + s * y) - (1 - q) * (w * y + s * x)))
        ask = bit = -1
        if k >= 0:
            u = 1 - high if bins[k] else high
            shift = 0.97 if different else 0.03
            direction = np.array([0.03, shift, 0.5, shift])
            magnitude = np.array([0.03, 0.97 if split else 0.03, 0.03 + 0.94 * u, 0.03])
            gain = information(p, magnitude) - information(p, direction)
            ask = int(
                (0, 1, (paid // 2) % 2, split and not different, gain > 1e-14)[method]
            )
            bit = bits[ask]
            paid += 1
            one = (direction, magnitude)[ask]
            post = p * (one if bit else 1 - one)
            p = post / post.sum()
        questions.append(ask)
        answers.append(bit)
        p = (95 * p + START) / 96
    return np.stack(probs), np.array(choices), np.array(questions), np.array(answers)


def fixture():
    rng = np.random.default_rng(671601)
    data = {
        "channel": np.array([0.6, -0.6, 0.599, -0.21, 0.83, -0.91]),
        "q": rng.uniform(0.01, 0.99, (2, 48)),
        "high": np.array(0.37),
    }
    shape = (2, 3, 32)
    observed = rng.integers(6, size=(*shape, 2))
    ticket = rng.integers(48, size=shape)
    pulse = rng.integers(2, size=(2, 3, 16, 1)) == np.arange(2)
    selected = np.where(
        pulse.reshape(shape), (np.arange(32) // 2 + np.arange(3)[:, None]) % 2, -1
    ).astype(np.int8)
    # Distinct potential responses per policy and path make leaks detectable.
    bits = rng.integers(2, size=(5, 4, *shape, 2), dtype=np.int8)
    return data, observed, ticket, selected, bits


class BitProbeTest(unittest.TestCase):
    def test_information_in_nats(self):
        likelihood = np.array([0.03, 0.97, 0.5, 0.97])
        self.assertAlmostEqual(
            model.information(START, likelihood),
            information(START, likelihood),
            places=14,
        )
        self.assertAlmostEqual(model.information(START, np.full(4, 0.1)), 0, places=14)
        self.assertEqual(model.TOL, 1e-14)

    def test_observer_is_sequential_and_cannot_buy_both_answers(self):
        data, observed, ticket, selected, bits = fixture()
        common = bits[0].astype(bool)
        expected = self.run_policy(
            data, observed, ticket, selected, np.broadcast_to(common, bits.shape)
        )
        z = model.predict(
            data,
            observed,
            ticket,
            selected,
            len(common),
            model.observer(common, selected),
        )
        for key in expected:
            np.testing.assert_array_equal(z[key], expected[key])
        purchase = model.observer(common, selected)
        first = z["ask"][..., 0]
        self.assertRaises(ValueError, purchase, 1, z["ask"][..., 1])
        self.assertRaises(ValueError, purchase, 0, np.full_like(first, 2))
        self.assertRaises(ValueError, purchase, 0, first.astype(float))
        np.testing.assert_array_equal(purchase(0, first), z["reply"][..., 0])
        self.assertRaises(ValueError, purchase, 0, np.where(first < 0, -1, 1 - first))
        self.assertRaises(
            ValueError,
            model.predict,
            data,
            observed,
            ticket,
            selected,
            len(common),
            lambda t, q: np.full_like(q, 2),
        )

    def run_policy(self, data, observed, ticket, selected, bits):
        rounds = []

        def purchase(t, ask):
            self.assertEqual(t, len(rounds))
            self.assertEqual(ask.shape, bits.shape[:-2])
            self.assertEqual(ask.dtype, np.int8)
            self.assertTrue(np.isin(ask, [-1, 0, 1]).all())
            np.testing.assert_array_equal(
                ask < 0, np.broadcast_to(selected[..., t] < 0, ask.shape)
            )
            rounds.append(ask.copy())
            return np.where(
                ask < 0, -1, np.where(ask == 0, bits[..., t, 0], bits[..., t, 1])
            ).astype(np.int8)

        result = model.predict(
            data, observed, ticket, selected, bits.shape[1], purchase
        )
        self.assertEqual(len(rounds), selected.shape[-1])
        np.testing.assert_array_equal(result["ask"], np.stack(rounds, -1))
        return result

    def test_all_questions_and_posterior_by_scalar_enumeration(self):
        data, observed, ticket, selected, bits = fixture()
        z = self.run_policy(data, observed, ticket, selected, bits)
        self.assertEqual(z["prob"].shape, (5, 4, 2, 3, 32, 4))
        self.assertEqual(z["action"].shape, (2, 5, 4, 2, 3, 32))
        np.testing.assert_array_equal((z["ask"] >= 0).reshape(-1, 2).sum(1), 1)
        np.testing.assert_allclose(z["prob"].sum(-1), 1, rtol=0, atol=1e-14)
        for key in np.ndindex(*bits.shape[:-2]):
            policy, _, g, path = key
            expected = reference(
                data["channel"][observed[g, path]],
                data["q"][:, ticket[g, path]].T,
                selected[g, path],
                bits[key],
                float(data["high"]),
                policy,
            )
            np.testing.assert_allclose(z["prob"][key], expected[0], rtol=0, atol=2e-14)
            np.testing.assert_array_equal(
                z["action"][(slice(None), *key)], expected[1].T
            )
            np.testing.assert_array_equal(z["ask"][key], expected[2])
            np.testing.assert_array_equal(z["reply"][key], expected[3])
        self.assertEqual(set(z["ask"][4].flat), {-1, 0, 1})

    def test_unpaid_answers_and_trajectories_never_leak(self):
        *args, bits = fixture()
        z = self.run_policy(*args, bits)
        flipped = bits ^ (z["ask"][..., None] != np.arange(2))
        again = self.run_policy(*args, flipped)
        for key in ("action", "ask", "reply", "prob"):
            np.testing.assert_array_equal(z[key], again[key])
        # Alter one policy's paid response and its entire remaining future.
        key = (4, 2, 1, 0)
        t = np.flatnonzero(z["ask"][key] >= 0)[4]
        bits[key][t:] ^= 1
        later = self.run_policy(*args, bits)
        others = np.ones(bits.shape[:-2], bool)
        others[key] = False
        for name in ("prob", "reply", "ask"):
            np.testing.assert_array_equal(z[name][others], later[name][others])
        np.testing.assert_array_equal(
            z["action"][:, others], later["action"][:, others]
        )
        np.testing.assert_array_equal(
            z["prob"][..., : t + 1, :], later["prob"][..., : t + 1, :]
        )
        for name in ("ask", "action"):
            np.testing.assert_array_equal(
                z[name][..., : t + 1], later[name][..., : t + 1]
            )
        self.assertNotEqual(z["reply"][key][t], later["reply"][key][t])
        self.assertGreater(
            abs(z["prob"][key][t + 1] - later["prob"][key][t + 1]).max(), 1e-6
        )

    def test_equal_information_prefers_direction(self):
        data, observed, ticket, selected, bits = fixture()
        data["high"] = np.array(0.5)
        # Both positive and in the upper magnitude bin, including 0.6 exactly.
        observed[:] = [0, 4]
        z = self.run_policy(data, observed, ticket, selected, bits)
        for policy in (0, 3, 4):
            self.assertEqual(set(z["ask"][policy].flat), {-1, 0})

    def test_direction_alone_cannot_separate_swap_and_mirror(self):
        data, observed, ticket, selected, bits = fixture()
        observed[:] = [0, 3]
        bits[..., 0] = 1
        bits[:, 0, ..., 1] = 1
        bits[:, 1, ..., 1] = 0
        z = self.run_policy(data, observed, ticket, selected, bits)
        np.testing.assert_array_equal(z["prob"][0, 0], z["prob"][0, 1])
        np.testing.assert_array_equal(z["prob"][0, ..., 1], z["prob"][0, ..., 3])
        # DDBB has both kinds of evidence and distinguishes the two worlds.
        self.assertTrue((z["prob"][2, 0, ..., -1, 1] > 0.8).all())
        self.assertTrue((z["prob"][2, 1, ..., -1, 3] > 0.8).all())

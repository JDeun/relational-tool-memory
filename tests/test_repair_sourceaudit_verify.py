"""Synthetic choices and exact cases for R7104."""

import unittest

import numpy as np
import rtm_repair_sourceaudit_policy as policy
import rtm_repair_sourceaudit_verify as check
from rtm_repair_tagbank_tools import bank


class SourceAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = policy.prev.panel(bank())
        cls.index = cls.data["index"]
        cls.truth = 1 - 2 * cls.index[:, 2]
        action, posterior = policy.actions()
        cls.policy = {
            **policy.observe(cls.data),
            "action": action,
            "posterior": posterior,
            "quality": policy.QUALITY,
            "noise": policy.NOISE,
            "calls": np.array([1, 1, 1, 0, 0, 0, 1]),
        }

    def test_posterior_and_observations(self):
        check.replay(self.data, self.policy)
        action, posterior = check.rules()
        np.testing.assert_array_equal(action[:, 0, 0], [-1, -1, -1, 0, 0])
        np.testing.assert_array_equal(action[:, 1, 0], [0, 0, 1, 1, 1])
        np.testing.assert_array_equal(action[:, 0, 2], [-1, -1, -1, -1, 1])
        np.testing.assert_array_equal(action[:, 0, 5], [-1, 0, 0, 0, 1])
        np.testing.assert_allclose(posterior[2], [0.2, 0.8])
        for key, value in self.policy.items():
            bad = value.copy()
            bad.flat[0] = "wrong" if value.dtype.kind == "U" else 1 - int(value.flat[0])
            with self.subTest(key=key), self.assertRaises(ValueError):
                check.replay(self.data, {**self.policy, key: bad})

    def test_probabilities(self):
        freq = check.frequencies()
        np.testing.assert_array_equal(freq[..., :3].sum(-1), 1_000_000)
        np.testing.assert_array_equal(freq[..., 2:].sum(-1), 1_000_000)
        # At r=.5, K is symmetric and 11 of 16 histories support either signal.
        np.testing.assert_array_equal(
            freq[0, 2, 2, 0], [343750, 343750, 312500, 550000, 137500]
        )
        np.testing.assert_array_equal(freq[..., 3, :], freq[..., 6, :])
        np.testing.assert_array_equal(freq[..., 4, 2], 1_000_000)
        for i, e in enumerate(check.NOISE):
            np.testing.assert_array_equal(freq[:, :, i, 1, 4], 100_000 * e)
        np.testing.assert_array_equal(freq[:, 0, 2, 3, 3], [100000, 900000])
        self.assertGreater(freq[1, 0, 2, 0, 4], freq[0, 0, 2, 0, 4])

    def test_current_and_live_checks(self):
        choice = np.zeros((2, 6, 11, 128), dtype=int)
        choice[:, 0] = self.truth
        choice[:, 2:4] = -self.truth
        # Both wrong cannot occur, so an arbitrary reader there must have no effect.
        choice[:, 1] = self.truth
        choice[:, 4] = self.truth
        choice[:, 5] = -self.truth
        got = check.expected(choice, self.index)["rate"]
        self.assertEqual(got.shape, (2, 5, 5, 7, 2, 11, 128))
        for i, err in enumerate(check.NOISE / 10):
            np.testing.assert_allclose(got[:, :, i, 1], 1 - err)
            np.testing.assert_allclose(got[0, 0, i, 6], (7 * 0.1 + 1 - err) / 8)
            np.testing.assert_allclose(got[1, 0, i, 6], (7 * 0.9 + 1 - err) / 8)
        np.testing.assert_allclose(got[:, :, :, 4], 0.5)

    def test_controls_and_leave_one_group_out(self):
        choice = np.zeros((2, 6, 11, 128), dtype=int)
        choice[:, :, 10] = self.truth
        choice[:, :, 2] = self.truth * (self.index[:, 0] == 0)
        got = check.expected(choice, self.index)

        def gaps(context):
            live = (7 * context + 0.8) / 8
            return np.tile([0, context - live, context - 0.5, context - 0.5375], (2, 1))

        np.testing.assert_allclose(got["delta"], gaps(0.5625), atol=1e-12)
        np.testing.assert_allclose(got["leave"][0], gaps(0.5), atol=1e-12)
        np.testing.assert_allclose(got["leave"][1], gaps(0.5 + 0.5 / 7), atol=1e-12)

    def test_verify_and_reject_corrupt_rates(self):
        rng = np.random.default_rng(710411)
        choice = rng.integers(-1, 2, (2, 6, 11, 128))
        fixed = {"choice": choice, "passed": np.array([True, False])}
        got = check.expected(choice, self.index)
        # Enumerate all four previous outcomes explicitly at r=.7, reversed,
        # inspection error=.3, with each of the two uncertain variants equally likely.
        reference = np.zeros((7, 2, 11, 128))
        for bits in np.ndindex((2,) * 7):
            k = sum(bits[:4])
            correct, noisy, v = bits[4:]
            prob = 0.5 * 0.7**k * 0.3 ** (4 - k)
            prob *= (0.3 if correct else 0.7) * (0.3 if noisy else 0.7)
            action = self.policy["action"][k, correct ^ noisy]
            for m, decision in enumerate(action):
                sign = decision * (2 * correct - 1)
                state = 0 if sign == 1 else (2 + v if sign == -1 else 4 + v)
                reward = (1 + choice[:, state] * self.truth) / 2
                if m == 6:
                    reward = (7 * reward + 1 - noisy) / 8
                reference[m] += prob * reward
        np.testing.assert_allclose(got["rate"][1, 3, 3], reference, atol=1e-12, rtol=0)
        report = check.verify(self.data, fixed, self.policy, got)
        self.assertEqual(report["checked"], 985600)
        self.assertFalse(report["passed"])
        for key, values in got.items():
            bad = values.copy()
            bad.flat[-1] += 1e-7
            with self.subTest(key=key), self.assertRaises(ValueError):
                check.verify(self.data, fixed, self.policy, {**got, key: bad})

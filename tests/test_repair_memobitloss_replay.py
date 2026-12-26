"""Closed-form tests for Bayesian replay of two binary report branches."""

import unittest

import numpy as np
from rtm_repair_memobitloss_replay import replay

_PROFILES = np.array(
    [
        [int(bit) for bit in rule]
        for rule in (
            "00001111",
            "11110000",
            "00110011",
            "11001100",
            "01010101",
            "10101010",
            "10011001",
            "01100110",
        )
    ]
)


def _fixture(beta=0):
    rng = np.random.default_rng(30)
    state = np.array([rng.permutation(8) for _ in range(256)])
    bits = rng.integers(2, size=(256, 8, 5))
    bits[..., 4] = state // 4
    bits[..., 1] = bits[..., 0] ^ (state // 2 % 2)
    bits[..., 3] = bits[..., 2] ^ (state % 2)
    labels = rng.permutation(np.arange(128) % 8)
    train = _PROFILES[labels[:, None], state[:128]]
    unit = np.eye(8)[np.r_[labels, np.arange(128) % 8]]
    emb = unit * rng.uniform(0.03, 30.0, size=(256, 1))
    choice = rng.integers(8, size=128)
    order = rng.permutation(np.arange(8192) % 128)
    prob = rng.choice([0.05, 0.45, 0.50, 0.70, 0.95], size=8192)
    return state[128:], (emb, bits, train, choice, beta, order, prob)


class BitLossReplayTest(unittest.TestCase):
    def test_uniform_prior_uninformative_reports_and_tolerance(self):
        states, args = _fixture()
        order, prob = args[-2:]
        prob.fill(0.5)
        prob[:3] = (0.5 + 1e-13, 0.5 + 5e-13, 0.5 + 2e-12)
        args[3][order[:3]] = 0
        out = replay(*args)
        self.assertEqual(out.dtype, np.bool_)
        self.assertEqual(out.shape, (8192, 2, 8, 2))
        expected = states[order] >= 4
        np.testing.assert_array_equal(out[:, 0, :, 0], expected)
        expected[1:3] = ~expected[1:3]
        np.testing.assert_array_equal(out[:, 1, :, 0], expected)
        self.assertFalse(out[:2, :, :, 1].any())
        self.assertFalse(out[3:, :, :, 1].any())
        self.assertTrue(out[2, 1, states[order[2]] == 0, 1].item())

    def test_analytical_posterior_for_nonuniform_prior(self):
        states, args = _fixture(np.array(1.0))
        choice, _, order, prob = args[3:]
        out = replay(*args)
        # Unit-normalized one-hot embeddings become regular simplex vertices
        # after centering. Their prior odds are exp(1 - (-1/7)).
        for i in range(0, len(order), 73):
            sentence = order[i]
            profiles = _PROFILES[:, states[sentence]]
            prior = np.ones(8)
            prior[sentence % 8] = np.exp(8 / 7)
            for report in (0, 1):
                matches = _PROFILES[:, choice[sentence]] == report
                weights = prior * np.where(matches, prob[i], 1 - prob[i])
                binary = np.average(profiles, axis=0, weights=weights) > 0.5 + 1e-12
                np.testing.assert_array_equal(
                    out[i, report, :, 0], profiles[weights.argmax()]
                )
                np.testing.assert_array_equal(out[i, report, :, 1], binary)
        self.assertTrue(np.any(out[..., 0] != out[..., 1]))

    def test_inversion_symmetry_and_extreme_confidence(self):
        _, args = _fixture(256)
        prob = args[-1]
        out = replay(*args)
        np.testing.assert_array_equal(out[:, ::-1], replay(*args[:-1], 1 - prob))
        prob[:2] = [np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0)]
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            replay(*args)

    def test_invalid_inputs(self):
        for idx, value in (
            (0, np.nan),
            (1, 0),
            (2, 1),
            (3, 8),
            (5, -1),
            (6, 0),
            (6, 1),
        ):
            _, args = _fixture()
            args[idx][0] = value
            with self.subTest(idx=idx, value=value), self.assertRaises(ValueError):
                replay(*args)

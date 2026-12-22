"""Synthetic profiles, branch consistency and independent rule enumeration."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memofollow_direct as base
from rtm_repair_memodispute_direct import NAMES, direct


def _signs(states):
    q, main, partner = np.where((states[..., None] & [4, 2, 1]) > 0, 1, -1).T
    return np.array(
        [q, -q, main, -main, partner, -partner, main * partner, -main * partner]
    ).T


def fixture():
    rng = np.random.default_rng(621)
    states = np.array([rng.permutation(8) for _ in range(256)])
    x, y = rng.integers(2, size=(2, 256, 8))
    bits = np.stack((x, x ^ (states >> 1 & 1), y, y ^ (states & 1), states >> 2), -1)
    emb = rng.normal(size=(256, 19))
    signs = _signs(np.arange(8))
    profiles = signs.T[rng.permutation(128) % 8]
    train = (1 + np.take_along_axis(profiles, states[:128], axis=1)) // 2
    choice = rng.integers(8, size=128)
    coeff = rng.normal(size=(128, 3, 4))
    # Average uniformly over the four signed rules compatible with each reply.
    coeff[:, 2] = signs[choice, ::2] / 4
    coeff[:, 1] = -coeff[:, 2]
    return (emb, bits, train, choice, coeff), states, profiles


class TestDisputeDirect(unittest.TestCase):
    def test_original_order_and_all_methods(self):
        args, states, profiles = fixture()
        emb, bits, train, choice, coeff = args
        result = direct(*args)
        self.assertEqual(result.shape, (128, 2, 8, 24))
        self.assertEqual(result.dtype, np.float64)
        self.assertEqual(len(set(NAMES)), 24)
        self.assertEqual(NAMES[2::2], tuple(name + "Max" for name in base.NAMES))
        self.assertEqual(NAMES[3::2], tuple(name + "Soft" for name in base.NAMES))
        raw = base.direct(emb, bits, train)
        x = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        x -= x[:128].mean(0)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        for i, pos in enumerate(states[128:]):
            signed = _signs(pos)
            chosen = np.flatnonzero(pos == choice[i])[0]
            for a, reply in enumerate((-1, 1)):
                np.testing.assert_allclose(
                    result[i, a, chosen], reply, rtol=0, atol=1e-12
                )
                np.testing.assert_array_equal(
                    result[i, a, :, 0], signed[:, ::2] @ coeff[i, a + 1]
                )
                keep = np.flatnonzero(profiles[:, choice[i]] == reply)
                nearest = keep[np.argmax(x[keep] @ x[128 + i])]
                np.testing.assert_array_equal(
                    result[i, a, :, 1], profiles[nearest, pos]
                )
                if i > 9:
                    continue
                allowed = np.flatnonzero(signed[chosen] == reply)
                rules = signed[:, allowed]
                for j, margin in enumerate(raw[i].T):
                    score = np.mean(rules * margin[:, None], axis=0)
                    winner = np.flatnonzero(score >= max(score) - 1e-12)[0]
                    weight = np.exp(8 * score)
                    soft = np.average(rules, axis=1, weights=weight)
                    np.testing.assert_array_equal(
                        result[i, a, :, 2 + 2 * j], rules[:, winner]
                    )
                    np.testing.assert_allclose(
                        result[i, a, :, 3 + 2 * j], soft, rtol=0, atol=1e-12
                    )

    def test_zero_embeddings_tie_order_and_margin_threshold(self):
        args, states, profiles = fixture()
        emb, _, _, choice, coeff = args
        emb[:] = 0
        coeff[0, 1] = [1e-12, 0, 0, 0]
        coeff[0, 2] = [2e-12, 0, 0, 0]
        result = direct(*args)
        np.testing.assert_array_equal(result[0, 0, :, 0], 0)
        np.testing.assert_array_equal(np.abs(result[0, 1, :, 0]), 2e-12)
        for i, pos in enumerate(states[128:]):
            for a, reply in enumerate((-1, 1)):
                row = np.flatnonzero(profiles[:, choice[i]] == reply)[0]
                np.testing.assert_array_equal(result[i, a, :, 1], profiles[row, pos])
                q = np.where((pos >> 2) == (choice[i] >> 2), reply, -reply)
                np.testing.assert_array_equal(result[i, a, :, 2], q)
        np.testing.assert_array_equal(result[1:, ..., 3], result[1:, ..., 0])

    def test_rule_ties_within_tolerance(self):
        args, states, _ = fixture()
        args[3][:] = 7
        scores = np.zeros((128, 8, 11))
        for i, amplitude in enumerate((0.75e-12, 2e-12)):
            scores[i, :, 0] = amplitude * _signs(states[128 + i])[:, 2]
        with patch.object(base, "direct", return_value=scores):
            result = direct(*args)
        np.testing.assert_array_equal(result[0, 1, :, 2], _signs(states[128])[:, 0])
        np.testing.assert_array_equal(result[1, 1, :, 2], _signs(states[129])[:, 2])

    def test_permutations_and_no_prior_or_other_test_dependency(self):
        args, _, _ = fixture()
        emb, bits, train, choice, coeff = args
        expected = direct(*args)
        perm = np.array([4, 5, 1, 6, 0, 3, 7, 2])
        coeff[:, 0] = 1e6
        emb[-1] *= -1
        actual = direct(emb, bits[:, perm], train[:, perm], choice, coeff)
        np.testing.assert_allclose(
            actual[:-1], expected[:-1, :, perm], rtol=0, atol=1e-12
        )

    def test_invalid_input_or_no_compatible_case(self):
        args, _, _ = fixture()
        for i, value in (
            (0, args[0][:255]),
            (1, args[1].astype(float)),
            (2, np.zeros_like(args[2])),
            (3, args[3] + 8),
            (3, args[3].astype(float)),
            (4, args[4][:, :2]),
            (4, np.full_like(args[4], np.inf)),
        ):
            bad = list(args)
            bad[i] = value
            with self.subTest(arg=i), self.assertRaises(ValueError):
                direct(*bad)

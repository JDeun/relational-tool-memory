"""Synthetic posterior calculations for the two noisy-bit decision rules."""

import unittest

import numpy as np
from rtm_repair_memobitloss_read import read


def fixture():
    rng = np.random.default_rng(903)
    emb = rng.normal(size=(256, 15))
    states = np.array([rng.permutation(8) for _ in range(256)])
    a, b = rng.integers(2, size=(2, 256, 8))
    bits = np.stack((a, a ^ (states // 2 % 2), b, b ^ (states % 2), states // 4), -1)
    # Construct each rule by evaluating its predicate on the shuffled records.
    change_a = bits[:, :, 0] != bits[:, :, 1]
    change_b = bits[:, :, 2] != bits[:, :, 3]
    predicates = [bits[:, :, 4] == 1, change_a, change_b, change_a == change_b]
    table = np.stack(
        [r for predicate in predicates for r in (predicate, ~predicate)], axis=1
    )
    label = rng.permutation(128) % 8
    train = table[np.arange(128), label].astype(np.int64)
    choice = rng.integers(8, size=128)
    order = rng.integers(128, size=8192)
    p = rng.uniform(0.01, 0.99, size=8192)
    return (
        [emb, bits, train, choice, np.array(4.0), order, p],
        states,
        label,
        table[128:],
    )


class TestBitLossRead(unittest.TestCase):
    def test_enumeration(self):
        args, states, label, table = fixture()
        emb, _, _, choice, beta, order, p = args
        result = read(*args)
        self.assertEqual(result.shape, (8192, 2, 8, 2))
        self.assertEqual(result.dtype, np.bool_)
        self.assertTrue(np.any(result[..., 0] != result[..., 1]))
        x = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        x -= x[:128].mean(0)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        for case in (0, 1, 2, 19, 81, 223, 3321, 4507, 8191):
            i = order[case]
            sim = x[:128] @ x[i + 128]
            prior = np.exp(beta * np.array([max(sim[label == j]) for j in range(8)]))
            asked = np.flatnonzero(states[i + 128] == choice[i])[0]
            for value in (0, 1):
                matches = table[i, :, asked] == value
                posterior = prior * np.where(matches, p[case], 1 - p[case])
                winner = np.argmax(posterior)
                soft = np.average(table[i], weights=posterior, axis=0) > 0.5 + 1e-12
                np.testing.assert_array_equal(
                    result[case, value, :, 0], table[i, winner]
                )
                np.testing.assert_array_equal(result[case, value, :, 1], soft)

    def test_uninformative_evidence_and_close_ties(self):
        args, states, _, table = fixture()
        args[4] = 0
        args[5][:] = 0
        args[3][:] = 0
        args[6][:] = 0.5
        args[6][:4] += [0, 0.15e-12, 0.5e-12, 2e-12]
        result = read(*args)
        # At state 0 the first rule predicts zero. For a one report the
        # posterior log gap is roughly four times the reliability offset.
        np.testing.assert_array_equal(result[0, 1, :, 0], table[0, 0])
        np.testing.assert_array_equal(result[1, 1, :, 0], table[0, 0])
        np.testing.assert_array_equal(result[2, 1, :, 0], table[0, 1])
        check_pos = np.flatnonzero(states[128] == 0)[0]
        np.testing.assert_array_equal(
            result[:4, 1, check_pos, 1], [False, False, False, True]
        )
        self.assertFalse(result[0, ..., 1].any())

    def test_report_symmetry_and_reordered_states(self):
        args, _, _, _ = fixture()
        args[4] = 256.0
        args[6][:2] = [np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0)]
        result = read(*args)
        perm = np.array([6, 5, 4, 3, 7, 0, 2, 1])
        args[1] = args[1][:, perm]
        args[2] = args[2][:, perm]
        np.testing.assert_array_equal(read(*args), result[:, :, perm])
        args[6][:] = 0.875
        base = read(*args)
        args[6][:] = 0.125
        np.testing.assert_array_equal(read(*args), base[:, ::-1])

    def test_constant_embeddings_and_absent_training_rule(self):
        args, *_ = fixture()
        args[0][:] = 1
        baseline = read(*args)
        args[4] = 0.0
        np.testing.assert_array_equal(read(*args), baseline)
        args[2][0, 0] ^= 1
        with self.assertRaises(ValueError):
            read(*args)

    def test_invalid_arguments(self):
        args, *_ = fixture()
        for index, value in (
            (0, args[0][:128]),
            (1, args[1][128:]),
            (2, args[2] + 1),
            (3, args[3] + 8),
            (4, -1),
            (4, np.array([0])),
            (5, args[5] + 128),
            (6, np.zeros(8192)),
            (6, np.ones(8192)),
            (6, np.full(8192, np.nan)),
        ):
            bad = args.copy()
            bad[index] = value
            with self.subTest(index=index), self.assertRaises(ValueError):
                read(*bad)

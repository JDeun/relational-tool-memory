"""Analytic cosine and calibration fixtures for response-gap replay."""

import unittest

import numpy as np
from rtm_repair_memogapcheck_replay import replay


def _inputs():
    rng = np.random.default_rng(31)
    states = np.stack([rng.permutation(8) for _ in range(256)])
    bits = rng.integers(2, size=(256, 8, 5))
    bits[..., 4] = states >> 2
    bits[..., 1] = bits[..., 0] ^ ((states >> 1) & 1)
    bits[..., 3] = bits[..., 2] ^ (states & 1)
    rules = np.array(
        [
            [int(x) for x in s]
            for s in (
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
    ids = np.arange(128) % 8
    train = rules[ids[:, None], states[:128]]
    group = np.arange(128) // 8
    emb = np.tile(np.eye(8), (32, 1))
    emb *= rng.uniform(0.01, 10, size=(256, 1))
    return emb, bits, train, group, rng.integers(8, size=128)


class GapCheckReplayTest(unittest.TestCase):
    def test_centered_simplex_and_first_near_optimum(self):
        args = _inputs()
        results = replay(*args)
        for key, shape in (("loss", (10,)), ("beta", ()), ("gap", (128,))):
            self.assertEqual(results[key].shape, shape)
            self.assertEqual(results[key].dtype, np.float64)
        # Within-rule similarity 1, between-rule similarity -1/7.
        grid = np.array([0, 1, 2, 4, 8, 16, 32, 64, 128, 256])
        expected = np.log1p(7 * np.exp(-8 * grid / 7))
        np.testing.assert_allclose(results["loss"], expected, atol=1e-14, rtol=0)
        self.assertEqual(results["beta"], 32)
        np.testing.assert_allclose(results["gap"], 8 / 7, atol=1e-14, rtol=0)

    def test_entire_family_held_out_and_gap_conditioned_on_query(self):
        _, bits, train, group, choice = _inputs()
        # Same-family pairs of rules share an embedding, so leaving out only
        # the training row would give a close match for a competing rule.
        pair_ids = (np.arange(128) % 8 // 4) * 2 + np.arange(128) % 2
        emb = np.eye(64)[4 * group + pair_ids]
        emb = np.vstack((emb, np.repeat(emb[:1], 128, axis=0)))
        # Both quantity-positive and main-change rules fit the same vector.
        # They agree in 000 and disagree in 010.
        choice[::2], choice[1::2] = 0, 2
        result = replay(emb, bits, train, group, choice)
        np.testing.assert_allclose(result["loss"], np.log(8), atol=1e-14, rtol=0)
        self.assertEqual(result["beta"], 0)
        np.testing.assert_allclose(result["gap"][::2], 64 / 63)
        np.testing.assert_allclose(result["gap"][1::2], 0, atol=1e-15)

    def test_test_inputs_do_not_affect_fit(self):
        args = _inputs()
        before = replay(*args)
        args[0][128:] = args[0][0]
        args[4][:] = 3
        after = replay(*args)
        for key in ("beta", "loss"):
            np.testing.assert_array_equal(before[key], after[key])

    def test_invalid_states_rules_and_groups(self):
        for index, change in (
            (0, lambda x: x[0].fill(np.nan)),
            (1, lambda x: x[0].fill(0)),
            (2, lambda x: x[0].fill(1)),
            (2, lambda x: np.bitwise_xor(x[0], 1, out=x[0])),
            (3, lambda x: x.fill(1)),
            (4, lambda x: x.fill(8)),
        ):
            args = _inputs()
            change(args[index])
            with self.subTest(index=index), self.assertRaises(ValueError):
                replay(*args)

"""R7619. Synthetic hand calculations for causal ambiguity and adaptive routes."""

import unittest

import numpy as np
import rtm_repair_memocause_verify as v


def fixture(pairs=None):
    if pairs is None:
        pairs = [(n, n + 10) for n in range(8)]
    runs = np.empty((32, 3, 3), dtype="U16")
    runs[:, :, 0] = ["(9,)", "(12,)", "(25,)"]
    runs[:, 2, 1:] = ["28", "29"]
    for i, w in np.ndindex(32, 2):
        runs[i, :2, 1 + w] = pairs[2 * (i % 4) + w]
    return {"runs": runs}, {
        "pick": np.ones((32, 8, 8), dtype=np.int8),
        "actions": np.zeros((2, 32, 8, 8, 8, 5, 5), dtype=np.int8),
        "full": np.zeros((2, 32, 8, 8, 8, 5), dtype=np.int8),
    }


class TestMemoCauseVerify(unittest.TestCase):
    def test_unique_answers_and_independent_coin(self):
        d, x = fixture()
        clean, damaged, linked = np.eye(3)
        uncertain = (clean + damaged) / 2
        confusion = np.array(
            [
                [clean, uncertain, linked],
                [clean, uncertain, damaged],
                [clean, damaged, damaged],
                [clean, damaged, linked],
                [clean, (uncertain + damaged) / 2, (damaged + linked) / 2],
            ]
        )
        expected = {
            "accuracy": np.array([5 / 6, 1 / 2, 2 / 3, 1, 3 / 4]),
            "calls": np.array([1.5, 1, 1.5, 2, 1.5]),
            "confusion": confusion,
            "response": np.full((2, 5, 2), 0.5),
            "bound": 1.0,
        }
        v.verify(d, x, {}, expected)
        for key, value in expected.items():
            with self.subTest(key=key), self.assertRaises(AssertionError):
                v.verify(d, x, {}, {**expected, key: value + 0.01})

    def test_identical_observations_from_two_causes(self):
        # For each truth, two of six wrong donors are identical to one
        # of the single corruptions. The higher-weight cause is corruption.
        pairs = [(0, 10), (1, 11), (0, 11), (1, 10), (2, 12), (3, 13), (2, 13), (3, 12)]
        d, x = fixture(pairs)
        y = v.recount(d, x)
        self.assertAlmostEqual(float(y["bound"]), 8 / 9)
        self.assertAlmostEqual(float(y["accuracy"][3]), 8 / 9)
        np.testing.assert_allclose(y["calls"], [13 / 9, 1, 14 / 9, 2, 13 / 9])
        np.testing.assert_allclose(y["confusion"][3, 2], [0, 1 / 3, 2 / 3])

    def test_shared_first_replies_not_shared_pairs(self):
        # A first-reply collision need not make the *full* observation
        # ambiguous. Each donor still has a unique second reply.
        d, x = fixture([(n % 2, 10 + n) for n in range(8)])
        x["pick"].fill(2)
        left = v.recount(d, x)
        x["pick"].fill(0)
        right = v.recount(d, x)
        self.assertEqual(float(left["bound"]), 1)
        self.assertAlmostEqual(float(left["accuracy"][3]), 5 / 6)
        np.testing.assert_allclose(left["calls"], [4 / 3, 1, 5 / 3, 2, 4 / 3])
        np.testing.assert_allclose(right["calls"], [1.5, 1, 1.5, 2, 1.5])
        np.testing.assert_allclose(left["confusion"][1, 2], [0.5, 0.5, 0])
        np.testing.assert_allclose(right["confusion"][1, 2], [0, 1, 0])

    def test_repair_and_full_are_independent(self):
        d, x = fixture()
        sign = 1 - 2 * (np.arange(8) % 2)
        delta = x["actions"][0, ..., 0, :]
        full = x["full"][0]
        # The two-call response is wrong by delta and correct by final logits.
        # Only a corrected first slot gets nonzero credit on the first
        # single-record path. The same applies to the second for full.
        delta[..., 0] = -sign[:, None]
        delta[..., 1] = delta[..., 3] = sign[:, None]
        full[..., 0] = sign[:, None]
        full[..., 2] = full[..., 4] = sign
        x["pick"].fill(2)
        left = v.recount(d, x)["response"]
        np.testing.assert_allclose(left[0, :, 0], [0.5, 1, 0.5, 0, 0.5])
        np.testing.assert_allclose(left[0, :, 1], [0.75, 0.5, 0.75, 1, 0.75])
        np.testing.assert_allclose(left[1], 0.5)
        x["pick"].fill(0)
        right = v.recount(d, x)["response"]
        np.testing.assert_allclose(right[0, :, 0], [0.25, 0.5, 0.25, 0, 0.25])
        np.testing.assert_allclose(right[0, :, 1], 1)
        x["pick"].fill(1)
        np.testing.assert_allclose(v.recount(d, x)["response"], (left + right) / 2)

    def test_invalid_choice_or_vote(self):
        d, x = fixture()
        x["pick"][0, 0, 0] = 3
        with self.assertRaises(ValueError):
            v.recount(d, x)
        x["pick"][0, 0, 0] = 1
        x["full"][0, 0, 0, 0, 0, 0] = -2
        with self.assertRaises(ValueError):
            v.recount(d, x)

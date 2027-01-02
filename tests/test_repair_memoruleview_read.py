"""Synthetic checks of state-local signed rules and marginal decoding."""

import unittest

import numpy as np
from rtm_repair_memoruleview_read import read


def fixture():
    rng = np.random.default_rng(971)
    states = np.stack([rng.permutation(8) for _ in range(256)]).reshape(2, 128, 8)
    scores = rng.normal(size=(2, 128, 2, 8, 8, 8))
    return scores, states


def votes(state):
    high = state >= 4
    main = state % 4 >= 2
    partner = state % 2 == 1
    answers = [high, main, partner, main == partner]
    return np.array(
        [v for b in answers for v in ((1 if not b else -1), (1 if b else -1))]
    )


class TestRuleViewRead(unittest.TestCase):
    def test_score_order_and_explicit_margins(self):
        scores, states = fixture()
        scores = scores.astype(np.float32)
        result = read(scores, states)
        self.assertEqual(result.shape, (2, 128, 2, 8, 12))
        self.assertEqual(result.dtype, np.float64)
        for m, i, reply, row in np.ndindex(2, 3, 2, 8):
            signs = votes(states[m, i, row])
            expected = []
            for arm in (0, 1, 2, 4, 6, 7):
                vector = scores[m, i, reply, row, arm].astype(float)
                expected.extend(
                    [signs[vector.argmax()], np.average(signs, weights=np.exp(vector))]
                )
            np.testing.assert_allclose(
                result[m, i, reply, row], expected, rtol=0, atol=1e-14
            )

    def test_all_candidates_and_permuted_states(self):
        scores, states = fixture()
        scores.fill(-1e300)
        for i in range(8):
            scores[:, i, ..., i] = 1e300
        result = read(scores, states.astype(np.uint64))
        for m, i, reply, row in np.ndindex(2, 8, 2, 8):
            np.testing.assert_array_equal(
                result[m, i, reply, row], votes(states[m, i, row])[i]
            )

    def test_only_one_state_and_arm_changes(self):
        scores, states = fixture()
        before = read(scores, states)
        scores[..., [3, 5], :] *= -1
        np.testing.assert_array_equal(read(scores, states), before)
        scores[1, 77, 1, 5, 4] = 0
        expected = before.copy()
        expected[1, 77, 1, 5, 6:8] = [votes(states[1, 77, 5])[0], 0]
        np.testing.assert_array_equal(read(scores, states), expected)

    def test_first_maximum_and_soft_zero(self):
        scores, states = fixture()
        scores.fill(0)
        scores[0, 0, 1, 0, 0, 1] = 1e-13
        scores[0, 0, 1, 0, 1, 1] = 1e-10
        out = read(scores, states)
        signs = votes(states[0, 0, 0])
        self.assertEqual(out[0, 0, 0, 0, 0], signs[0])
        self.assertEqual(out[0, 0, 1, 0, 0], signs[1])
        self.assertEqual(out[0, 0, 1, 0, 1], 0)
        self.assertGreater(out[0, 0, 1, 0, 3] * signs[1], 1e-12)

    def test_bad_inputs(self):
        scores, states = fixture()
        for a, b in (
            (scores[..., :7], states),
            (scores.astype(int), states),
            (scores + np.nan, states),
            (scores + np.inf, states),
            (scores, states.astype(float)),
            (scores, states + 1),
            (scores, np.zeros_like(states)),
        ):
            with self.assertRaises(ValueError):
                read(a, b)

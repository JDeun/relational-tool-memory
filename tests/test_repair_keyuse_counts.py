"""R7395. Synthetic display order, held-out objects and calibration-only tests."""

import unittest

import numpy as np
from rtm_repair_keyuse_counts import clean, verify_votes


def _fixture(width):
    route = np.column_stack(
        (list(np.ndindex(40, 2, 2, 2)), np.repeat(np.arange(160), 2))
    )
    y = 1 - 2 * (route[:, 2] ^ route[:, 3])
    hidden = np.random.default_rng(7395).normal(size=(320, width)).astype(np.float32)
    unit = hidden.astype(float)
    unit /= np.sqrt((unit**2).sum(1, keepdims=True))
    gram = unit[:64] @ unit[:64].T
    alpha = np.linalg.solve(gram + 0.1 * np.eye(64), y[:64])
    prediction = (unit @ unit[:64].T) @ alpha
    direct = np.sign(prediction[::2] - prediction[1::2])

    # A common margin favors A on every individual display. Correct votes
    # only emerge after differencing the two opposite action presentations.
    logits = np.zeros((23, 320, 2))
    logits[..., 0] = 8
    logits[0, :, 0] += 1 - 2 * route[:, 3]
    logits[1, :, 0] += y
    logits[2, :, 0] -= y
    # Variants 4 and 5 tie on calibration. Variant 5 is better on test.
    direction = np.where(route[:, 0] < 8, 1, 1 - 2 * route[:, 1])
    direction[route[:, 0] == 8] = 0
    logits[11, :, 0] += direction * y
    logits[12, :, 0] -= direction * y
    logits[13, :, 0] += y
    logits[14, :, 0] -= y
    # Variant zero gets the first key right but ties on the second.
    logits[3, :, 0] += y
    votes = np.empty((160, 2, 5), np.int8)
    votes[..., 0] = 1
    votes[..., 1] = y[::2, None] * [1, -1]
    votes[..., 2] = direct[:, None] * [1, -1]
    votes[..., 3] = votes[..., 1] * direction[::2, None]
    votes[..., 4] = -votes[..., 3]
    return route, logits, hidden, 4, votes


class KeyUseCounts(unittest.TestCase):
    def test_primal_readout_matches_dual_and_winner_uses_both_keys(self):
        for width in (9, 80):
            args = _fixture(width)
            self.assertIsNone(verify_votes(*args))
        route, logits, hidden, _, votes = args
        for wrong in (0, 5):
            with self.assertRaises(ValueError):
                verify_votes(route, logits, hidden, wrong, votes)
        # Larger raw hidden norms must not influence the result.
        self.assertIsNone(verify_votes(route, logits, hidden * 4, 4, votes))

    def test_clean_grouping_and_half_credit(self):
        route, _, _, _, votes = _fixture(9)
        given = clean(route, votes)
        self.assertEqual(given.shape, (32, 2, 5))
        np.testing.assert_allclose(given[..., 0], 0.5)
        np.testing.assert_allclose(given[..., 1], 1)
        np.testing.assert_allclose(given[0, :, 3:], 0.5)
        np.testing.assert_allclose(given[1:, 0, 3], 1)
        np.testing.assert_allclose(given[1:, 1, 3], 0)
        np.testing.assert_allclose(given[..., 4], 1 - given[..., 3])
        votes[:32] *= -1
        np.testing.assert_array_equal(clean(route, votes), given)

    def test_degenerate_projection_and_first_tied_variant(self):
        route, logits, hidden, _, votes = _fixture(9)
        logits.fill(0)
        votes.fill(0)
        hidden.fill(1)
        self.assertIsNone(verify_votes(route, logits, hidden, 0, votes))
        hidden[5] = 0
        with self.assertRaises(ValueError):
            verify_votes(route, logits, hidden, 0, votes)

    def test_rejects_vote_and_route_mutations(self):
        route, logits, hidden, selected, votes = _fixture(9)
        for method in range(5):
            bad = votes.copy()
            bad[159, 1, method] *= -1
            with self.assertRaises(ValueError):
                verify_votes(route, logits, hidden, selected, bad)
        route[[4, 5]] = route[[5, 4]]
        with self.assertRaises(ValueError):
            clean(route, votes)

import unittest

import numpy as np
from field_cache import Cache
from field_policy import choose, decode, pick, update


def scores(weights, roots, target):
    distributions = roots
    for layer in weights:
        distributions = layer @ distributions
    return [
        sum(
            probability * (3, 1, 0)[(guess ^ outcome).bit_count()]
            for outcome, probability in enumerate(distributions[target])
        )
        for guess in range(4)
    ]


def brute_force(w, roots, target, cost):
    """Condition and fully recalculate both outcomes of every uncertain probe."""
    current = max(scores(w, roots, target))
    payoffs = {}
    for action, probability in enumerate(w.flat):
        if not 0 < probability < 1:
            continue
        i, j, k = np.unravel_index(action, w.shape)
        yes, no = w.copy(), w.copy()
        yes[i, j] = np.eye(w.shape[1])[k]
        no[i, j, k] = 0
        no[i, j] /= no[i, j].sum()
        payoffs[action] = probability * max(scores(yes, roots, target)) + (
            1 - probability
        ) * max(scores(no, roots, target))
    best = max(payoffs.values(), default=current)
    if best - cost <= current + 1e-10:
        return -1
    return min(a for a, value in payoffs.items() if best - value <= 1e-10)


class TestFieldPolicy(unittest.TestCase):
    def test_brute_force(self):
        rng = np.random.default_rng(486901002)
        for width in (2, 3, 4, 6):
            for levels in (1, 2, 4):
                for cost in (0, 0.05, 0.4):
                    w = rng.integers(0, 5, size=(levels, width, width)).astype(float)
                    w[:, :, 0] += 1
                    w /= w.sum(axis=-1, keepdims=True)
                    roots = np.eye(4)[rng.integers(4, size=width)]
                    c = Cache(w, roots)
                    snapshot = c.values.copy()
                    for target in range(width):
                        guess = pick(c.values[-1, target])
                        self.assertIs(type(guess), int)
                        values = scores(w, roots, target)
                        self.assertAlmostEqual(values[guess], max(values), delta=1e-10)
                        action = choose(c, target, cost)
                        self.assertIs(type(action), int)
                        self.assertEqual(action, brute_force(w, roots, target, cost))
                    np.testing.assert_array_equal(c.values, snapshot)
                    np.testing.assert_array_equal(c.weights, w)

    def test_pick_rewards_partial_match_and_breaks_ties(self):
        self.assertEqual(pick([0.32, 0.31, 0, 0.37]), 1)
        self.assertEqual(pick([0.5 - 1e-11, 0, 0, 0.5 + 1e-11]), 0)
        self.assertEqual(pick([0.5 - 1e-8, 0, 0, 0.5 + 1e-8]), 3)

    def test_probe_ties_and_cost_roundoff(self):
        roots = np.eye(4)
        w = np.full((1, 4, 4), 0.25)
        c = Cache(w, roots)
        # Uniform prior scores 1.25, any probe delivers 2 before cost.
        self.assertEqual(choose(c, 0, 0.75 - 5e-11), -1)
        self.assertEqual(choose(c, 0, 0.75 - 2e-10), 0)
        self.assertEqual(choose(c, 2, 0), 8)
        for eps, winner in ((1e-11, 0), (1e-8, 1)):
            c.replace(1, 0, [0.25 - eps, 0.25 + eps, 0.25, 0.25])
            self.assertEqual(choose(c, 0, 0), winner)

    def test_update_and_decode(self):
        roots = np.eye(4)[:3]
        w = np.stack((np.eye(3), np.eye(3), np.eye(3)))
        w[1, 2] = [0.4, 0.35, 0.25]
        self.assertEqual(decode(16, 3), (2, 2, 1))
        for reply, posterior in ((0, [8 / 13, 0, 5 / 13]), (1, [0, 1, 0])):
            c = Cache(w, roots)
            counts = update(c, 16, reply)
            self.assertEqual(counts["index_updates"], 1 + reply)
            self.assertEqual(counts["visited"], 2)
            np.testing.assert_allclose(c.weights[1, 2], posterior)
            np.testing.assert_allclose(c.values[3, 2], [*posterior, 0])
            self.assertEqual(choose(c, 2, 0), -1 if reply else 15)

    def test_no_useful_probe_and_impossible_replies(self):
        w = np.array([[[1.0, 0.0], [0.5, 0.5]]])
        c = Cache(w, np.eye(4)[[0, 0]])
        self.assertEqual(choose(c, 1, 0), -1)
        for action, reply in ((0, 0), (1, 1), (2, 2), (-1, 0)):
            with self.assertRaises(ValueError):
                update(c, action, reply)
        np.testing.assert_array_equal(c.weights, w)


if __name__ == "__main__":
    unittest.main()

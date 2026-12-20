import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_archive_policy as m


def table(n):
    return np.array(
        [
            (k, a, x, c, z)
            for k in range(n + 1)
            for a in range(k + 1)
            for x in range(a + 1)
            for c in range(n - k + 1)
            for z in range(c + 1)
        ]
    )


def brute(states, probs, stop, price, horizon):
    """Enumerate every inspection sequence from each state on a small archive."""
    n = int(states[:, 0].max())
    lookup = {tuple(row): i for i, row in enumerate(states)}

    def search(k, a, x, c, z):
        i = lookup[k, a, x, c, z]
        choices = [(horizon * stop[i], 0)]
        if a < k:
            costs = [search(k, a + 1, x + b, c, z)[0] for b in (0, 1)]
            choices.append((price + np.average(costs, weights=probs[i, [1, 2]]), 1))
        if c < n - k:
            costs = [search(k, a, x, c + 1, z + b)[0] for b in (0, 1)]
            choices.append((price + np.average(costs, weights=probs[i, [0, 3]]), 2))
        return min(choices)

    return np.array([search(*row) for row in states]).T


class ArchivePolicy(unittest.TestCase):
    def test_all_transitions_on_permuted_grid(self):
        states = np.random.default_rng(31).permutation(table(4)).astype(np.int8)
        child = m.graph(states)
        self.assertEqual(child.shape, (len(states), 2, 2))
        self.assertEqual(child.dtype, np.int64)
        for i, (k, a, x, c, z) in enumerate(states):
            for bit in (0, 1):
                if a < k:
                    np.testing.assert_array_equal(
                        states[child[i, 0, bit]], [k, a + 1, x + bit, c, z]
                    )
                else:
                    self.assertEqual(child[i, 0, bit], -1)
                if c < 4 - k:
                    np.testing.assert_array_equal(
                        states[child[i, 1, bit]], [k, a, x, c + 1, z + bit]
                    )
                else:
                    self.assertEqual(child[i, 1, bit], -1)

    def test_each_state_against_exhaustive_search(self):
        rng = np.random.default_rng(5671)
        states = rng.permutation(table(3))
        probs = rng.dirichlet([2, 3, 4, 1], size=len(states))
        stop = rng.uniform(0.08, 0.25, len(states))
        horizons = [7, 1, 3, 7]
        acts, costs = m.solve(states, m.graph(states), probs, stop, horizons)
        self.assertEqual(acts.shape, (4, len(states)))
        self.assertEqual(acts.dtype, np.int8)
        self.assertEqual(costs.dtype, np.float64)
        for i, h in enumerate(horizons):
            ref, action = brute(states, probs, stop, 0.015, h)
            np.testing.assert_array_equal(acts[i], action)
            np.testing.assert_allclose(costs[i], ref, atol=1e-14, rtol=0)

    def test_stop_priority_and_shared_price(self):
        states = table(2)
        child = m.graph(states)
        probs = np.tile([0.1, 0.2, 0.3, 0.4], (len(states), 1))
        stop = np.full(len(states), 0.125)
        actions, _ = m.solve(states, child, probs, stop, [1, 4], price=0)
        np.testing.assert_array_equal(actions, 0)
        roots = np.flatnonzero((states[:, 1] + states[:, 3]) == 0)
        stop[roots] = 0.25
        actions, costs = m.solve(states, child, probs, stop, [1, 4], price=0.125)
        # At K=0 only match is available. At K=1 both cost the same.
        np.testing.assert_array_equal(actions[:, roots], [[0, 0, 0], [2, 1, 1]])
        np.testing.assert_array_equal(costs[:, roots], [[0.25] * 3, [0.625] * 3])
        empty = table(0)
        a, v = m.solve(empty, m.graph(empty), probs[:1], [0.125], [8])
        np.testing.assert_array_equal(a, [[0]])
        np.testing.assert_array_equal(v, [[1.0]])

    def test_malformed_graph_and_policy_inputs(self):
        states = table(2)
        for bad in (
            states[1:],
            np.vstack((states[1:], states[1])),
            states[:, :4],
            states.astype(float),
            states - 1,
        ):
            with self.assertRaises(ValueError):
                m.graph(bad)
        child = m.graph(states)
        posterior = np.full((len(states), 4), 0.25)
        args = [states, child, posterior, np.full(len(states), 0.25), [1, 2], 0.01]
        for i, bad in (
            (1, child[:, ::-1]),
            (1, child.astype(float)),
            (2, posterior * 0.99),
            (2, np.tile([0, 0.5, 0.25, 0.25], (len(states), 1))),
            (3, [-1] * len(states)),
            (3, np.full(len(states), np.nan)),
            (4, []),
            (4, [1.5]),
            (4, [0]),
            (5, np.nan),
            (5, -0.01),
        ):
            trial = args.copy()
            trial[i] = bad
            with self.subTest(i=i), self.assertRaises(ValueError):
                m.solve(*trial)


if __name__ == "__main__":
    unittest.main()

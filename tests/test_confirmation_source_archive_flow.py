"""Check archive stopping probabilities against full ordered tiny histories."""

import unittest
from itertools import product

import numpy as np
import rtm_carry_online_budget_confirmation_source_archive_flow as m


def graph(n):
    rng = np.random.default_rng(77)
    states = [
        (k, a, x, c, z)
        for k in range(n + 1)
        for a in range(k + 1)
        for x in range(a + 1)
        for c in range(n - k + 1)
        for z in range(c + 1)
    ]
    rng.shuffle(states)
    lookup = {s: i for i, s in enumerate(states)}
    children = np.full((len(states), 2, 2), -1, dtype=np.int64)
    actions = np.zeros((6, len(states)), dtype=np.int8)
    for i, (k, a, x, c, z) in enumerate(states):
        choices = [0]
        if a < k:
            choices.append(1)
            children[i, 0] = [lookup[k, a + 1, x + b, c, z] for b in range(2)]
        if c < n - k:
            choices.append(2)
            children[i, 1] = [lookup[k, a, x, c + 1, z + b] for b in range(2)]
        actions[1, i] = choices[-1]
        actions[2, i] = 1 if a < k else 0
        actions[3, i] = 2 if c < n - k else 0
        actions[4:, i] = rng.choice(choices, size=2)
    return np.array(states), children, actions


def enumerate_stops(n, states, actions, worlds):
    lookup = {tuple(s): i for i, s in enumerate(states)}
    result = np.zeros((len(actions), len(worlds), len(states)))
    for history in product(range(4), repeat=n):
        mass = worlds[:, list(history)].prod(axis=1)
        mismatch = [v // 2 for v in history if v in (1, 2)]
        match = [v // 2 for v in history if v in (0, 3)]
        k = len(mismatch)
        for j, policy in enumerate(actions):
            a = c = 0
            while True:
                state = lookup[k, a, sum(mismatch[:a]), c, sum(match[:c])]
                if policy[state] == 0:
                    result[j, :, state] += mass
                    break
                if policy[state] == 1:
                    a += 1
                else:
                    c += 1
    return result


class TestArchiveFlow(unittest.TestCase):
    def setUp(self):
        self.worlds = np.array([[0.11, 0.4, 0.14, 0.35], [0.47, 0.12, 0.33, 0.08]])

    def test_tiny_archives_and_adaptive_stops(self):
        for n in (0, 1, 3, 4):
            states, child, actions = graph(n)
            output = m.flow(states, child, actions, self.worlds)
            expected = enumerate_stops(n, states, actions, self.worlds)
            self.assertEqual(output.dtype, np.float64)
            self.assertEqual(output.shape, (6, 2, len(states)))
            np.testing.assert_allclose(output, expected, atol=1e-14, rtol=0)
            np.testing.assert_allclose(output.sum(-1), 1, atol=1e-14, rtol=0)
            np.testing.assert_array_equal(output.transpose(0, 2, 1)[actions != 0], 0)

    def test_merge_different_categories_and_b_outcomes(self):
        # At K=2, after one mismatch, decide which category to inspect next
        # using the first b. Both paths can reach a=2, x=1, c=1, z=0.
        states, child, _ = graph(3)
        k, a, x, c, _ = states.T
        action = np.zeros(len(k), dtype=int)
        action[(k == 2) & (a == 0)] = 1
        action[(k == 2) & (a == 1) & ((x == 0) | (c == 1))] = 1
        action[(k == 2) & (c == 0) & ((a == 2) | ((a == 1) & (x == 1)))] = 2
        result = m.flow(states, child, action[None], self.worlds)
        idx = np.flatnonzero((states == [2, 2, 1, 1, 0]).all(1)).item()
        np.testing.assert_allclose(result[0, :, idx], 6 * self.worlds[:, :3].prod(1))
        expected = enumerate_stops(3, states, action[None], self.worlds)
        np.testing.assert_allclose(result, expected, atol=1e-14, rtol=0)

    def test_reject_infeasible_actions_even_at_unreachable_states(self):
        states, child, actions = graph(3)
        for j in (1, 2):
            i = np.flatnonzero(
                (child[:, j - 1, 0] < 0) & (states[:, 1] + states[:, 3] > 0)
            )[0]
            policies = actions.copy()
            policies[0, i] = j
            with self.assertRaises(ValueError):
                m.flow(states, child, policies, self.worlds)
        with self.assertRaises(ValueError):
            m.flow(states, child, actions + 1, self.worlds)

    def test_reject_broken_child_and_index_tables(self):
        states, child, actions = graph(3)
        parent = np.flatnonzero(child[:, 0, 0] >= 0)[0]
        for value in (-1, len(states), child[parent, 0, 1]):
            broken = child.copy()
            broken[parent, 0, 0] = value
            with self.assertRaises(ValueError):
                m.flow(states, broken, actions, self.worlds)
        with self.assertRaises(ValueError):
            m.flow(states, np.maximum(0, child), actions, self.worlds)
        duplicate = states.copy()
        duplicate[0] = duplicate[1]
        with self.assertRaises(ValueError):
            m.flow(duplicate, child, actions, self.worlds)
        with self.assertRaises(ValueError):
            m.flow(states[:-1], child[:-1], actions[:, :-1], self.worlds)

    def test_reject_invalid_worlds_and_types(self):
        states, child, actions = graph(1)
        for world in (
            self.worlds / 2,
            [[0.5, 0.5, 0, 0]],
            self.worlds * np.nan,
            self.worlds.T,
        ):
            with self.assertRaises(ValueError):
                m.flow(states, child, actions, world)
        for j in range(3):
            args = [states, child, actions, self.worlds]
            args[j] = args[j].astype(float)
            with self.assertRaises(ValueError):
                m.flow(*args)


if __name__ == "__main__":
    unittest.main()

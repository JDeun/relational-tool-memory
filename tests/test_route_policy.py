import itertools
import math
import unittest

import numpy as np
from route_policy import choose, condition, plan, values


def brute(p, tasks, probes, fees):
    choices = list(itertools.product((0, 1), repeat=2))

    def leaf(states):
        mass = math.fsum(p[s] for s in states)
        if not mass:
            return None, 0.0
        totals = []
        for left, right in choices:

            def reward(s, left=left, right=right):
                x = int(left == tasks[0, s])
                y = int(right == tasks[1, s])
                return x + y + x * y

            totals.append(math.fsum(p[s] * reward(s) for s in states))
        j = next(
            j for j, total in enumerate(totals) if (max(totals) - total) / mass <= 1e-12
        )
        return choices[j], totals[j]

    pair, skip = leaf(range(64))
    net = [skip]
    for diagnostic, fee in zip(probes, fees, strict=True):
        pay = 0.0
        for response in (0, 1):
            _, branch = leaf([s for s in range(64) if diagnostic[s] == response])
            pay += branch
        net.append(pay - fee)
    action = next(i - 1 for i, v in enumerate(net) if max(net) - v <= 1e-12)
    return pair, net, action


def two_states(batch):
    p = np.zeros((batch, 64))
    p[:, :2] = 0.5
    tasks = np.zeros((batch, 2, 64), dtype=int)
    tasks[:, :, 1] = 1
    probes = np.zeros((batch, 3, 64), dtype=int)
    probes[:, :, 1] = 1
    return p, tasks, probes


class TestRoutePolicy(unittest.TestCase):
    def test_full_enumeration_and_branch_observations(self):
        rng = np.random.default_rng(484901001)
        p = rng.random((48, 64))
        p[rng.random(p.shape) < 0.3] = 0
        p /= p.sum(axis=1, keepdims=True)
        tasks = rng.integers(2, size=(48, 2, 64))
        probes = rng.integers(2, size=(48, 3, 64))
        fees = rng.random((48, 3)) * 0.2
        probes[:2, :, :] = 0
        fees[2:4, :] = 2.5
        expected = [brute(*x) for x in zip(p, tasks, probes, fees, strict=True)]
        decisions, counts = plan(p, tasks, probes, fees, return_counts=True)
        np.testing.assert_array_equal(choose(p, tasks), [x[0] for x in expected])
        np.testing.assert_allclose(
            values(p, tasks, probes, fees), [x[1] for x in expected], rtol=0, atol=4e-15
        )
        np.testing.assert_array_equal(decisions, [x[2] for x in expected])
        self.assertEqual(set(decisions), {-1, 0, 1, 2})
        self.assertTrue(np.all((counts >= 0) & (counts <= 3)))
        original = p.copy()
        for j, answer in itertools.product(range(3), range(2)):
            compatible = probes[:, j] == answer
            post = np.where(compatible, p, 0)
            idx = post.sum(1) > 0
            got = condition(
                p[idx], probes[idx], np.full(idx.sum(), j), np.full(idx.sum(), answer)
            )
            np.testing.assert_allclose(got, post[idx] / post[idx].sum(1, keepdims=True))
            predictions = choose(got, tasks[idx])
            np.testing.assert_array_equal(
                predictions,
                [
                    brute(*x)[0]
                    for x in zip(got, tasks[idx], probes[idx], fees[idx], strict=True)
                ],
            )
        np.testing.assert_array_equal(p, original)

    def test_pruning_and_ties(self):
        p, tasks, probes = two_states(5)
        fees = np.array([[1.5, 2, 3], [0, 0, 0], [1, 0.5, 0.5], [1, 0.5, 0], [0, 0, 0]])
        p[4, :2] = [1, 0]
        actions, counts = plan(p, tasks, probes, fees, return_counts=True)
        np.testing.assert_array_equal(actions, [-1, 0, 1, 2, -1])
        np.testing.assert_array_equal(counts, [0, 1, 2, 3, 0])
        np.testing.assert_array_equal(choose(p, tasks), np.zeros((5, 2)))
        exhaustive = values(p, tasks, probes, fees)
        np.testing.assert_array_equal(exhaustive.argmax(axis=1) - 1, actions)
        np.testing.assert_array_equal(exhaustive[4], [3, 3, 3, 3])

    def test_global_near_tie(self):
        p, tasks, probes = two_states(2)
        fees = np.array([[1.5 - 7e-13, 1.5 - 1.4e-12, 2.0], [1.5 - 6e-13, 1.5, 2.0]])
        np.testing.assert_array_equal(plan(p, tasks, probes, fees), [0, -1])
        p[0, :2] = [0.5 - 1e-13, 0.5 + 1e-13]
        np.testing.assert_array_equal(choose(p, tasks)[0], [0, 0])

    def test_rare_branch_and_skip(self):
        p, tasks, probes = two_states(2)
        p[0, :3] = [1 - 1e-14, 7e-15, 3e-15]
        probes[0, 0, 2] = 1
        post = condition(p, probes, [0, -1], [1, -1])
        np.testing.assert_allclose(post[0, :3], [0, 0.7, 0.3])
        np.testing.assert_array_equal(post[1], p[1])
        np.testing.assert_array_equal(choose(post, tasks), [[1, 1], [0, 0]])
        fees = np.zeros((2, 3))
        self.assertAlmostEqual(
            values(p, tasks, probes, fees)[0, 1], 3 * (1 - 3e-15), delta=1e-15
        )

    def test_invalid_observation(self):
        p, _, probes = two_states(1)
        probes[:, 0] = 0
        for act, y in ((0, 1), (-1, 0), (0, -1), (3, 1), (-2, 0), (1, 2)):
            with self.assertRaises(ValueError):
                condition(p, probes, [act], [y])

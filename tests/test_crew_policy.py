"""Exact small policy enumerations, independent of the backward recursion."""

import unittest
from itertools import product

import numpy as np
from crew_policy import score_policy, solve


def _enumerate(r, y, z, costs):
    # 3 initial actions, 4 reply-dependent first assignments and 16
    # second assignments on the four remaining reachable histories.
    rows = []
    for a, f, g in product(
        range(3), product(range(2), repeat=2), product(range(2), repeat=4)
    ):
        net = -costs[a]
        for reply, old, new in product(range(2), repeat=3):
            first = f[reply]
            second = g[2 * reply + old]
            probability = 1.0
            for outcome, chance in (
                (reply, r[a]),
                (old, y[a, reply]),
                (new, z[a, reply, old, first]),
            ):
                probability *= chance if outcome else 1 - chance
            hits = int(first != old) + int(second != new)
            net += probability * (0, 1, 3)[hits]
        rows.append((a, f, g, net))
    return rows


def _fixture():
    r = np.array([[0.2, 0.5, 0.1], [0.0, 0.9, 1.0], [0.5, 0.5, 0.5]])
    y = np.array(
        [
            [[0.1, 0.9], [0.4, 0.6], [0.8, 0.9]],
            [[0.3, 0.3], [0.48, 0.52], [0.02, 0.98]],
            [[0.5, 0.5]] * 3,
        ]
    )
    z = np.linspace(0.01, 0.99, 72).reshape(3, 3, 2, 2, 2)
    z[1, 2] = 0.0
    z[2] = 0.5
    costs = np.array([[0.4, 0.1, 0.0], [0.1, 0.0, 0.2], [0.0, 0.0, 0.0]])
    return r, y, z, costs


class CrewPolicyTest(unittest.TestCase):
    def test_full_enumeration_and_fixed_policy(self):
        law = _fixture()
        a, f, g, values = solve(*law)
        for i in range(len(a)):
            case = [v[i] for v in law]
            rows = _enumerate(*case)
            self.assertEqual(len(rows), 192)
            truth = [
                max(net for k, _, _, net in rows if k == action) for action in range(3)
            ]
            np.testing.assert_allclose(values[i], truth, rtol=0, atol=1e-12)
            self.assertEqual(a[i], np.argmax(truth))
            first = tuple(f[i, a[i]])
            second = tuple(
                g[i, a[i], t, s, first[t]] for t, s in product(range(2), repeat=2)
            )
            net = next(
                net for k, p, q, net in rows if (k, p, q) == (a[i], first, second)
            )
            self.assertAlmostEqual(net, max(truth), places=12)

            # Score every fixed decision tree including the suboptimal ones.
            expanded = [np.repeat(v[None], len(rows), axis=0) for v in case]
            choices = np.array([k for k, _, _, _ in rows])
            station = np.zeros_like(expanded[1], dtype=int)
            final = np.zeros_like(expanded[2], dtype=int)
            for j, (k, p, q, _) in enumerate(rows):
                station[j, k] = p
                for t, s in product(range(2), repeat=2):
                    final[j, k, t, s, p[t]] = q[2 * t + s]
            recovered = score_policy(*expanded, choices, station, final)
            np.testing.assert_allclose(
                recovered, [row[3] for row in rows], rtol=0, atol=1e-12
            )

    def test_first_action_changes_second_law(self):
        r, y, z, costs = _fixture()
        costs[:] = 0
        y[:] = 0.55
        z[..., 0] = 0.5
        z[..., 1] = 1.0
        _, f, g, ev = solve(r, y, z, costs)
        # F=0 has higher immediate success but an uncertain second task.
        np.testing.assert_array_equal(f, 1)
        np.testing.assert_array_equal(g, 0)
        np.testing.assert_allclose(ev, 1.9)

    def test_conditional_tie_breaks(self):
        r, y, z, costs = _fixture()
        costs[2] = [2e-10, 0.5e-10, 0.0]
        a, f, g, _ = solve(r, y, z, costs)
        self.assertEqual(a[2], 1)
        np.testing.assert_array_equal(f[2], 0)
        np.testing.assert_array_equal(g[2], 0)
        # The same probability difference has twice the utility at Y != F.
        z[2] = 0.5 - 3.5e-11
        g = solve(r, y, z, costs)[2]
        np.testing.assert_array_equal(g[2, 0, 0], [[0, 1], [1, 0]])

    def test_invalid_inputs(self):
        for k, v in [(0, np.inf), (1, 1.1), (2, -1), (3, -0.1), (3, np.nan)]:
            law = _fixture()
            law[k].flat[0] = v
            with self.assertRaises(ValueError):
                solve(*law)
        law = _fixture()
        for k in range(4):
            args = list(law)
            args[k] = args[k][:, :2]
            with self.assertRaises(ValueError):
                solve(*args)
        a, f, g, _ = solve(*law)
        for bad in [
            (a + 3, f, g),
            (a, f.astype(float), g),
            (a, f, g - 2),
            (a[:1], f, g),
        ]:
            with self.assertRaises(ValueError):
                score_policy(*law, *bad)

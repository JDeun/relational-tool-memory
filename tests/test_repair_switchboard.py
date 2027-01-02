"""Offline switchboard checks on small synthetic worlds and real Python calls."""

import unittest
from itertools import permutations, product
from unittest.mock import patch

import numpy as np
import rtm_repair_switchboard_policy as policy
import rtm_repair_switchboard_receipt as receipt
import rtm_repair_switchboard_revise as revise


def fixture(n=12):
    rng = np.random.default_rng(672201)
    shape = (6, 1, n)
    routes = [[0, 1, 2, 3], [2, 3, 0, 1], [1, 3, 2, 0], [4, 4, 4, 4], [2, 3, 2, 3]]
    return {
        "source": rng.integers(2, size=(*shape, 4), dtype=np.int8),
        "fresh": rng.integers(2, size=(*shape, 4), dtype=np.int8),
        "variant": rng.integers(4, size=shape, dtype=np.int8),
        "route": np.broadcast_to(
            np.asarray(routes)[:, None, None, None, :], (5, *shape, 4)
        ).copy(),
    }


def best(values):
    return next(i for i, v in enumerate(values) if v >= max(values) - 1e-12)


def service(x, state, maps, j):
    mass = [state[-1] / 4] * 4
    for value, mapping in zip(state[:-1], maps, strict=True):
        left, right = mapping[2 * j : 2 * j + 2]
        mass[2 * x[left] + x[right]] += value
    return best(mass)


def update(prior, state, predictions, answer):
    w = [
        p * (0.99 if bit == answer else 0.01)
        for p, bit in zip(state[:-1], predictions, strict=True)
    ]
    w.append(0.5 * state[-1])
    total = sum(w)
    return [(31 * x / total + p) / 32 for x, p in zip(w, prior, strict=True)]


def scalar(rows, answers, method):
    """One policy on one path. Enumerate mappings and independent bit products."""
    maps = list(permutations(range(4)))
    limited = [(0, 1, 2, 3), (2, 3, 0, 1), (2, 1, 0, 3), (0, 3, 2, 1)]
    full = [0.85] + [0.005] * 23 + [0.035]
    small = [0.85] + [0.115 / 3] * 3 + [0.035]
    # Of the 23 nonidentity permutations, 5 retain this particular input
    # and 6 assign each of the other three inputs.
    single = [[0.875 if i == j else 0.03 for i in range(4)] + [0.035] for j in range(4)]
    p, r, z = full, small, single.copy()
    codes, flips, states = [], [], []
    for t, (x, answer) in enumerate(zip(rows, answers, strict=True)):
        cell = t % 4
        states.append(p)
        chances = []
        for dist in z:
            one = sum(dist[i] * x[i] for i in range(4)) + dist[-1] / 2
            chances.append([1 - one, one])
        separated = [
            best(
                [
                    chances[2 * j][a] * chances[2 * j + 1][b]
                    for a, b in product(range(2), repeat=2)
                ]
            )
            for j in range(2)
        ]
        codes.append(
            [
                [2 * x[0] + x[1], 2 * x[2] + x[3]],
                separated,
                [service(x, r, limited, j) for j in range(2)],
                [service(x, p, maps, j) for j in range(2)],
            ]
        )
        options = [-1] + [(t + k) % 4 for k in range(4)]
        inputs = [[bit ^ (i == k) for i, bit in enumerate(x)] for k in options]
        scores = []
        for trial in inputs:
            chance = p[-1] / 2 + sum(
                p[i] * (0.99 if trial[m[cell]] else 0.01) for i, m in enumerate(maps)
            )
            scores.append((0, -abs(sum(trial) - 2), -abs(chance - 0.5))[method])
        ix = best(scores)
        flips.append(options[ix])
        obs = inputs[ix]
        p = update(full, p, [obs[m[cell]] for m in maps], answer)
        r = update(small, r, [obs[m[cell]] for m in limited], answer)
        for j in range(4):
            if j == cell:
                continue
            z[j] = [(31 * a + b) / 32 for a, b in zip(z[j], single[j], strict=True)]
        z[cell] = update(single[cell], z[cell], obs, answer)
    return np.stack(states), np.array(flips), np.asarray(codes).transpose(1, 0, 2)


class SwitchboardTest(unittest.TestCase):
    def test_real_receipt_isolation_and_one_purchase_per_time(self):
        w = fixture(4)
        with patch.object(receipt.tools, "call", wraps=receipt.tools.call) as calls:
            book = receipt.vocabulary()
            self.assertEqual(calls.call_count, 6 * 4 * 4 * 4)
            self.assertEqual(book.shape, (6, 4, 4, 2))
            self.assertTrue(np.all(book[..., 0] != book[..., 1]))
            seen, raw = receipt.previous(w, book)
            np.testing.assert_array_equal(seen, w["source"])
            self.assertEqual(calls.call_count, 384 + 96)
            for f, path, t, j in np.ndindex(seen.shape):
                v = w["variant"][f, path, t]
                self.assertEqual(
                    raw[f, path, t, j], book[f, v, j % 2, seen[f, path, t, j]]
                )
            purchase = receipt.observer(w, book)
            shape = (3, 5, 6, 1)
            for t in range(4):
                flip = np.broadcast_to(
                    np.array([-1, t, (t + 2) % 4])[:, None, None, None], shape
                )
                for ix, invalid in (
                    (t + 1, flip),
                    (t, flip[0]),
                    (t, flip.astype(float)),
                    (t, np.full(shape, -2)),
                    (t, np.full(shape, 4)),
                ):
                    self.assertRaises(ValueError, purchase, ix, invalid)
                reply, raw = purchase(t, flip)
                self.assertRaises(ValueError, purchase, t, flip)
                self.assertEqual(calls.call_count, 480 + 90 * (t + 1))
                for key in np.ndindex(shape):
                    _, env, f, path = key
                    j = w["route"][env, f, path, t, t]
                    bit = (
                        w["fresh"][f, path, t, t]
                        if j == 4
                        else seen[f, path, t, j] ^ (j == flip[key])
                    )
                    self.assertEqual(reply[key], bit)
                    self.assertEqual(
                        raw[key], book[f, w["variant"][f, path, t], 2 + t % 2, bit]
                    )
            self.assertRaises(ValueError, purchase, 4, flip)
            self.assertFalse(any(c.args[2] == "target" for c in calls.call_args_list))
        with patch.object(
            receipt.tools, "call", return_value=("request", "unknown reply")
        ):
            self.assertRaises(ValueError, receipt.previous, w, book)

    def test_four_readers_and_three_intervention_rules(self):
        w = fixture(16)
        book = receipt.vocabulary()
        seen, _ = receipt.previous(w, book)
        z = policy.policy(seen, receipt.observer(w, book))
        self.assertEqual(z["codes"].shape, (3, 4, 5, 6, 1, 16, 2))
        for method, env, f in np.ndindex(3, 5, 6):
            key = (method, env, f, 0)
            states, flips, codes = scalar(
                seen[f, 0].tolist(), z["reply"][key].tolist(), method
            )
            np.testing.assert_allclose(z["state"][key], states, rtol=0, atol=1e-14)
            np.testing.assert_array_equal(z["flip"][key], flips)
            np.testing.assert_array_equal(z["codes"][method, :, env, f, 0], codes)
        # Competing readers actually differ on the synthetic panel.
        for reader in range(3):
            self.assertTrue(np.any(z["codes"][:, reader] != z["codes"][:, 3]))

    def test_replay_hides_future_and_restores_immutable_receipt(self):
        w = fixture()
        book = receipt.vocabulary()
        seen, _ = receipt.previous(w, book)
        log = policy.policy(seen, receipt.observer(w, book))
        original = log["reply"][2]
        flip = log["flip"][2]
        damaged = original.copy()
        t = 4
        damaged[1, 0, 0, t] ^= 1
        wrong, bad = revise.replay(seen, flip, damaged)
        state = log["state"][2]
        codes = log["codes"][2, 3]
        np.testing.assert_array_equal(wrong[..., : t + 1, :], state[..., : t + 1, :])
        np.testing.assert_array_equal(bad[..., : t + 1, :], codes[..., : t + 1, :])
        self.assertGreater(
            abs(wrong[1, 0, 0, t + 1] - state[1, 0, 0, t + 1]).max(), 0.001
        )
        other = np.ones(state.shape[:3], bool)
        other[1, 0, 0] = False
        np.testing.assert_array_equal(wrong[other], state[other])
        stored = log["raw"][2, 1, 0, 0, t]
        pair = book[0, w["variant"][0, 0, t], 2 + t % 2]
        damaged[1, 0, 0, t] = list(pair).index(stored)
        restored, fixed = revise.replay(seen, flip, damaged)
        np.testing.assert_array_equal(damaged, original)
        np.testing.assert_array_equal(restored, state)
        np.testing.assert_array_equal(fixed, codes)

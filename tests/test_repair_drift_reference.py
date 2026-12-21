"""Single-path reference for source-specific, pre-inspection drift estimates."""

import unittest

import numpy as np


def reference(xy, q, offered, explore, coin, damage, random_source=False):
    """Replay only the checks actually purchased, in chronological order."""
    xy = np.asarray(xy, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    offered, explore, coin, damage = map(np.asarray, (offered, explore, coin, damage))
    if xy.ndim != 2 or xy.shape[1] != 2 or damage.shape != xy.shape:
        raise ValueError("Expected two sources per request")
    n = len(xy)
    if any(x.shape != (n,) for x in (q, offered, explore, coin)):
        raise ValueError("Expected one value per request")
    if any(x.dtype.kind != "b" for x in (offered, explore, damage)):
        raise ValueError("Expected boolean check flags and damage indicators")
    if coin.dtype.kind not in "biu" or not np.isin(coin, (0, 1)).all():
        raise ValueError("Invalid source coin")
    if not np.isfinite(xy).all() or not np.all((0 <= q) & (q <= 1)):
        raise ValueError("Invalid observation or priority")

    prior = np.empty_like(xy)
    lifetime = np.empty_like(xy)
    weight = np.empty_like(xy)
    selected = np.full(n, -1, dtype=np.int64)
    reply = np.full(n, -1, dtype=np.int64)
    # Each list starts at zero and advances only on checks of its own source.
    cumulative = [[0], [0]]
    for i in range(n):
        for j, totals in enumerate(cumulative):
            count = len(totals) - 1
            recent = min(16, count)
            prior[i, j] = (1 + totals[-1] - totals[count - recent]) / (4 + recent)
            lifetime[i, j] = (1 + totals[-1]) / (4 + count)
        weight[i] = 1 - 2 * prior[i]
        if not offered[i]:
            continue
        chosen = int(coin[i])
        if not (random_source or explore[i]):
            terms = (q[i] * xy[i, 0], -(1 - q[i]) * xy[i, 1])
            gain = []
            for j, term in enumerate(terms):
                other = weight[i, 1 - j] * terms[1 - j]
                p = prior[i, j]
                checked = (1 - p) * abs(term + other) + p * abs(-term + other)
                gain.append(checked - abs(weight[i, j] * term + other))
            if abs(gain[0] - gain[1]) > 1e-12:
                chosen = int(gain[1] > gain[0])
        selected[i] = chosen
        observed = int(damage[i, chosen])
        reply[i] = observed
        weight[i, chosen] = 1 - 2 * observed
        totals = cumulative[chosen]
        totals.append(totals[-1] + observed)
    return {
        "prior": prior,
        "lifetime": lifetime,
        "selected": selected,
        "reply": reply,
        "weight": weight,
    }


class DriftReferenceTest(unittest.TestCase):
    def test_prior_before_reply_and_unchecked_weight(self):
        result = reference(
            np.ones((5, 2)),
            np.full(5, 0.5),
            [True, True, True, False, True],
            np.ones(5, bool),
            [0, 0, 0, 1, 1],
            np.tile([True, False], (5, 1)),
        )
        np.testing.assert_array_equal(result["selected"], [0, 0, 0, -1, 1])
        np.testing.assert_array_equal(result["reply"], [1, 1, 1, -1, 0])
        np.testing.assert_allclose(
            result["prior"][:, 0], [0.25, 0.4, 0.5, 4 / 7, 4 / 7]
        )
        np.testing.assert_allclose(result["prior"][:, 1], 0.25)
        np.testing.assert_allclose(result["prior"], result["lifetime"])
        np.testing.assert_allclose(
            result["weight"], [[-1, 0.5]] * 3 + [[-1 / 7, 0.5], [-1 / 7, 1]]
        )

    def test_window_counts_only_checks_of_one_source(self):
        n = 37
        damage = np.zeros((n, 2), bool)
        damage[[0, 2], 0] = True
        damage[3, 1] = True
        damage[5, 1] = True
        result = reference(
            np.ones((n, 2)),
            np.zeros(n),
            np.arange(n) < 36,
            np.zeros(n, bool),
            np.arange(n) % 2,
            damage,
            random_source=True,
        )
        np.testing.assert_allclose(result["prior"][32], [3 / 20, 3 / 20])
        np.testing.assert_allclose(result["prior"][-1], [1 / 20, 2 / 20])
        np.testing.assert_allclose(result["lifetime"][-1], [3 / 22, 3 / 22])

    def test_expected_gain_exploration_and_near_tie(self):
        def choose(xy, coin, explore=False, random_source=False):
            result = reference(
                [xy], [0.5], [True], [explore], [coin], [[False, False]], random_source
            )
            return result["selected"][0]

        self.assertEqual(choose([1, 0.5], 1), 0)
        self.assertEqual(choose([0.5, 1], 0), 1)
        self.assertEqual(choose([1, 0.5], 1, explore=True), 1)
        self.assertEqual(choose([0.5, 1], 0, random_source=True), 0)
        self.assertEqual(choose([1, 1], 1), 1)
        self.assertEqual(choose([1, 1 - 1e-12], 1), 1)
        self.assertEqual(choose([1, 1 - 1e-9], 1), 0)

    def test_unchecked_and_future_damage_do_not_leak(self):
        rng = np.random.default_rng(651301)
        n = 56
        args = (
            rng.uniform(-1, 1, (n, 2)),
            rng.random(n),
            rng.random(n) < 0.8,
            rng.random(n) < 0.3,
            rng.integers(2, size=n),
        )
        damage = rng.random((n, 2)) < 0.35
        before = reference(*args, damage)
        hidden = before["selected"][:, None] != np.arange(2)
        after = reference(*args, damage ^ hidden)
        for key in before:
            np.testing.assert_array_equal(after[key], before[key])
        for i in np.flatnonzero(args[2]):
            changed = damage.copy()
            changed[i:] = ~changed[i:]
            after = reference(*args, changed)
            for key in before:
                end = i + int(key in ("prior", "lifetime", "selected"))
                np.testing.assert_array_equal(after[key][:end], before[key][:end])
            self.assertNotEqual(after["reply"][i], before["reply"][i])


if __name__ == "__main__":
    unittest.main()

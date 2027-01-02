"""Synthetic checks of Hamming ambiguity, probes and conditional evidence."""

import unittest
from itertools import combinations, product

import numpy as np
from rtm_repair_memopair_replay import replay


def rules():
    values = []
    for q, m, p in product((0, 1), repeat=3):
        state = (q, m, p, int(m == p))
        values.append([bit for x in state for bit in (1 - x, x)])
    return np.array(values).T


def damaged(k):
    profiles = rules()
    flips = list(combinations(range(8), k))
    n = 8 * len(flips)
    observed = np.broadcast_to(profiles[np.arange(80) % 8], (n, 80, 8)).copy()
    sim = np.full((n, 80), -0.5, np.float64)
    for i, (label, flip) in enumerate(product(range(8), flips)):
        nearest = (i * 7) % 80
        observed[i, nearest] = profiles[label]
        observed[i, nearest, list(flip)] ^= 1
        sim[i, nearest] = 0.95
    return sim, observed


def slow(sim, records):
    """Enumerate hypotheses in ordinary column order, without bit packing."""
    table = rules()
    best = int(np.argmax(sim))
    error = np.count_nonzero(records[:, None] != table, axis=2)
    pools = [np.flatnonzero(e == e.min()) for e in error]
    votes = np.zeros(8)
    for i, pool in enumerate(pools):
        votes += np.exp(16 * sim[i]) * table[pool].mean(axis=0)
    gap = np.abs(votes / np.exp(16 * sim).sum() - 0.5)
    choice = np.flatnonzero(gap <= gap.min() + 1e-12)[0]
    # Compare integer imbalances. Probabilities 1/3 and 2/3 tie exactly.
    past = np.abs(2 * table[pools[best]].sum(axis=0) - len(pools[best])).argmin()

    peaks = np.full((5, 8), -2.0)
    for branch in range(5):
        for i, pool in enumerate(pools):
            if i == best and branch == 2:
                continue
            if i == best and branch >= 3:
                ids = np.flatnonzero(table[:, past] == branch - 3)
                e = error[i, ids]
                pool = ids[e == e.min()]
            weight = sim[i] - (0 if branch == 1 else np.log(len(pool)) / 16)
            peaks[branch, pool] = np.maximum(peaks[branch, pool], weight)
    return choice, past, peaks


class PairReplayTest(unittest.TestCase):
    def test_two_flips_have_four_unique_twelve_double_twelve_triple(self):
        sim, observed = damaged(2)
        z = replay(sim, observed)
        self.assertEqual(z["mask"].dtype, np.bool_)
        self.assertEqual(z["peaks"].dtype, np.float64)
        self.assertEqual(z["peaks"].shape, (224, 5, 8))
        self.assertEqual(z["choice"].dtype, np.int64)
        self.assertEqual(z["pastChoice"].dtype, np.int64)
        for label, block in enumerate(z["mask"].reshape(8, 28, 8)):
            self.assertTrue(block[:, label].all())
            np.testing.assert_array_equal(
                np.bincount(block.sum(axis=1)), [0, 4, 12, 12]
            )
        for i in range(len(sim)):
            c, p, v = slow(sim[i], observed[i])
            self.assertEqual(z["choice"][i], c)
            self.assertEqual(z["pastChoice"][i], p)
            np.testing.assert_allclose(z["peaks"][i], v, atol=1e-12, rtol=0)

    def test_one_flip_is_recoverable_even_if_alternate_reply_excludes_match(self):
        sim, observed = damaged(1)
        z = replay(sim, observed)
        np.testing.assert_array_equal(
            z["mask"], np.repeat(np.eye(8, dtype=bool), 8, axis=0)
        )
        np.testing.assert_array_equal(z["pastChoice"], 0)
        for i in range(64):
            # Opposite report forces a new minimum outside the original pool.
            other = 1 - rules()[i // 8, 0]
            self.assertGreater(z["peaks"][i, 3 + other].max(), 0.8)
            np.testing.assert_allclose(z["peaks"][i], slow(sim[i], observed[i])[2])

    def test_probe_uses_all_cases_and_first_nearest_on_tie(self):
        rng = np.random.default_rng(55)
        sim, observed = damaged(2)
        sim = sim[:12].copy()
        observed = observed[:12].copy()
        sim[:] = rng.uniform(-0.4, 0.93, size=sim.shape)
        for i in range(len(sim)):
            sim[i, i * 7] = sim[i, i * 7 + 1] = 1
        observed[-1, 1:] = rules()[3]
        sim[-1, 0] = 1
        sim[-1, 1:] = 0
        before = observed.copy()
        z = replay(sim, observed)
        np.testing.assert_array_equal(observed, before)
        self.assertTrue((z["choice"] != z["pastChoice"]).any())
        self.assertEqual(np.count_nonzero(z["peaks"][-1, 2] == -2), 7)
        for i in range(len(sim)):
            c, p, v = slow(sim[i], observed[i])
            self.assertEqual((z["choice"][i], z["pastChoice"][i]), (c, p))
            np.testing.assert_allclose(z["peaks"][i], v, rtol=0, atol=1e-12)

    def test_invalid_inputs(self):
        sim, observed = damaged(1)
        with self.assertRaisesRegex(ValueError, "cosine"):
            replay(sim[:, :-1], observed)
        with self.assertRaisesRegex(ValueError, "binary"):
            replay(sim, observed + 1)
        sim[0, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "cosine"):
            replay(sim, observed)

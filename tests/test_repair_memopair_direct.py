"""Direct-control tests using synthetic profiles in shuffled state order."""

import unittest

import numpy as np
from rtm_repair_memopair_direct import NAMES, direct

TABLE = np.array(
    [
        list(map(int, row))
        for row in (
            "11110000",
            "00001111",
            "11001100",
            "00110011",
            "10101010",
            "01010101",
            "01100110",
            "10011001",
        )
    ]
)


def _reference(sim, observed, choice, past_choice, reply, past):
    top = np.argmax(sim)
    peaks = np.full((3, 8), -2.0)
    sums = np.zeros((4, 8))
    for j, profile in enumerate(observed):
        dist = np.count_nonzero(profile != TABLE, axis=1)
        if j == top and past:
            dist[TABLE[:, past_choice] != reply] = 100
        closest = np.flatnonzero(dist == dist.min())
        value = sim[j] - np.log(len(closest)) / 16
        for k in closest:
            peaks[0, k] = max(peaks[0, k], value)
            peaks[1, k] = max(peaks[1, k], sim[j])
            if j != top:
                peaks[2, k] = max(peaks[2, k], value)
            for a, beta in enumerate((4, 16, 64)):
                sums[a, k] += np.exp(beta * sim[j]) / len(closest)
        likelihood = 0.25**dist * 0.75 ** (8 - dist)
        likelihood[dist == 100] = 0
        sums[3] += np.exp(16 * sim[j]) * likelihood / likelihood.sum()
    if not past:
        invalid = TABLE[:, choice] != reply
        peaks[:, invalid] = -np.inf
        sums[:, invalid] = -np.inf
    map_votes = TABLE[sums.argmax(1)]
    sums[~np.isfinite(sums)] = 0
    row_votes = sums @ (2 * TABLE - 1) > 0
    return np.vstack(
        (
            TABLE[peaks.argmax(1)],
            map_votes[:3],
            row_votes[:3],
            map_votes[3],
            row_votes[3],
        )
    ).T


class DirectTest(unittest.TestCase):
    def test_scalar_reference_both_queries(self):
        rng = np.random.default_rng(7113)
        n = 7
        states = rng.random((n, 8)).argsort(axis=1)
        sim = rng.uniform(-0.1, 0.1, (n, 80))
        choice, past_choice = rng.integers(8, size=(2, n))
        observed = TABLE[rng.integers(8, size=(n, 80))]
        for i in range(n):
            observed[i, sim[i].argmax(), rng.choice(8, 2, replace=False)] ^= 1
        given = direct(sim, observed, choice, past_choice, states)
        self.assertEqual(given.dtype, np.bool_)
        self.assertEqual(given.shape, (n, 2, 8, 2, 11))
        for i, reply, past in np.ndindex(n, 2, 2):
            want = _reference(
                sim[i], observed[i], choice[i], past_choice[i], reply, past
            )
            np.testing.assert_array_equal(given[i, reply, :, past], want[states[i]])

    def test_history_rematches_only_first_nearest(self):
        sim = np.full((1, 80), -0.7)
        sim[0, :2] = 0.8
        observed = np.tile(TABLE[1], (1, 80, 1))
        observed[0, 1] = TABLE[5]
        s = np.arange(8)[None]
        out = direct(sim, observed, [4], [0], s)[0]
        # Past reply 1 excludes q+, which predicted zero at state 0.
        # Several new nearest rules tie, so q+ loses support. The intact
        # second record wins the adjusted peak and the unconstrained drop.
        for reply in (0, 1):
            np.testing.assert_array_equal(
                out[reply, :, 1, NAMES.index("drop")], TABLE[5]
            )
        np.testing.assert_array_equal(out[1, :, 1, 0], TABLE[5])
        np.testing.assert_array_equal(out[0, :, 1, 0], TABLE[1])
        # Changing the unused probe cannot change a policy's actions.
        np.testing.assert_array_equal(
            out[:, :, 1], direct(sim, observed, [0], [0], s)[0, :, :, 1]
        )
        np.testing.assert_array_equal(
            out[:, :, 0], direct(sim, observed, [4], [7], s)[0, :, :, 0]
        )

    def test_peak_discount_and_vote_ties(self):
        sim = np.zeros((1, 80))
        sim[0, :2] = [0.9, 0.89]
        observed = np.tile(TABLE[7], (1, 80, 1))
        observed[0, 0] = 0
        states = np.arange(8)[None]
        # The nearest record cannot distinguish any of the eight profiles.
        out = direct(sim, observed, [0], [0], states)[0, 1, :, 0]
        np.testing.assert_array_equal(out[:, 0], TABLE[7])
        np.testing.assert_array_equal(out[:, 1], TABLE[0])
        np.testing.assert_array_equal(out[:, 2], TABLE[7])
        # A balanced pair in the current compatible set produces ties.
        sim.fill(0)
        observed[0, :40] = TABLE[0]
        observed[0, 40:] = TABLE[2]
        out = direct(sim, observed, [0], [0], states)[0, 1, :, 0]
        np.testing.assert_array_equal(out[:, 3], TABLE[0])
        for j in (6, 7, 8):
            np.testing.assert_array_equal(out[:, j], TABLE[0] & TABLE[2])

    def test_invalid_inputs(self):
        sim = np.zeros((2, 80))
        observed = np.zeros((2, 80, 8), int)
        choice = np.arange(2)
        states = np.tile(np.arange(8), (2, 1))
        good = [sim, observed, choice, choice, states]
        for k, bad in enumerate(
            (sim + np.nan, observed + 2, choice + 8, choice - 1, states * 0)
        ):
            args = good.copy()
            args[k] = bad
            with self.assertRaises(ValueError):
                direct(*args)

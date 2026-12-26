import unittest
from itertools import product

import numpy as np
from rtm_carry_online_budget_confirmation_source_order_temporal_controls import (
    filtering,
    frequency,
)

CATALOG = np.array(list(product((0, 1), repeat=6)), dtype=np.int8).reshape(64, 2, 3)


def enumerate_states(record, rate):
    """Use full path weights, without updating intermediate posteriors."""
    outcomes = [0.0, 0.0]
    for path in product((0, 1), repeat=4):
        switches = sum(path[i] != path[i + 1] for i in range(3))
        weight = 0.5 * rate**switches * (1 - rate) ** (3 - switches)
        for i, (sentinel, target) in enumerate(record.T):
            if path[i] == 1:
                weight *= 0.5 if sentinel == target else 0
            else:
                weight *= 0.25
        outcomes[path[3]] += weight
    return outcomes[1] / sum(outcomes)


class TemporalControls(unittest.TestCase):
    def test_pool_before_smoothing(self):
        counts = np.zeros(64, dtype=int)
        hits = np.zeros_like(counts)
        # Rows 1 and 8 both match at times 1 and 2. Row 2 matches at 1 and 3.
        counts[[1, 8, 2]] = [8, 2, 5]
        hits[[1, 8, 2]] = [8, 0, 4]
        result = frequency(CATALOG, counts, hits)
        self.assertEqual(result.shape, (64, 3))
        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_allclose(result[1], [6 / 12, 9 / 17, 8 / 10])
        np.testing.assert_allclose(result[8], [6 / 12, 9 / 17, 0])
        np.testing.assert_allclose(result[2], [3 / 7, 9 / 17, 3 / 7])
        np.testing.assert_allclose(result[4], [0, 9 / 17, 0])
        np.testing.assert_array_equal(result[0], [0, 0, 0])

    def test_full_group_reference(self):
        rng = np.random.default_rng(57)
        catalog = rng.permutation(CATALOG)
        counts = rng.integers(0, 25, size=64)
        hits = rng.binomial(counts, 0.7)
        output = frequency(catalog, counts, hits)
        matches = [tuple(a == b) for a, b in catalog]
        for i, m in enumerate(matches):
            groups = [
                [j for j, other in enumerate(matches) if other == m],
                [j for j, other in enumerate(matches) if sum(other) == sum(m)],
                [i],
            ]
            for k, group in enumerate(groups):
                # Algebraically equivalent to transforming the smoothed fraction.
                value = (2 * hits[group].sum() - counts[group].sum()) / (
                    counts[group].sum() + 2
                )
                self.assertAlmostEqual(output[i, k], max(0.0, value))

    def test_filter_full_paths(self):
        for rate in (0.0, 1 / 8, 0.35, 0.5, 0.875):
            reference = [enumerate_states(item, rate) for item in CATALOG]
            result = filtering(CATALOG, rate)
            self.assertEqual(result.shape, (64,))
            np.testing.assert_allclose(result, reference, rtol=0, atol=1e-14)

    def test_fourth_event_and_recency(self):
        p = filtering(CATALOG, 1 / 8)
        # A mismatch at event 3 rules out coupling then, but the state may switch.
        self.assertEqual(p[1], 1 / 8)
        self.assertLess(p[1], p[2])
        self.assertLess(p[2], p[4])
        np.testing.assert_allclose(filtering(CATALOG, 0.5), 0.5)
        stable = filtering(CATALOG, 0)
        np.testing.assert_allclose(stable[0], 8 / 9)
        self.assertEqual(stable[4], 0)

    def test_reject_invalid_histories_and_frequencies(self):
        counts = np.ones(64, dtype=int)
        for catalog in (CATALOG[:63], CATALOG * 2, np.zeros_like(CATALOG)):
            with self.assertRaises(ValueError):
                frequency(catalog, counts, counts)
            with self.assertRaises(ValueError):
                filtering(catalog, 1 / 8)
        for hits in (counts[:63], -counts, counts * 2, counts * 0.5, counts + np.nan):
            with self.assertRaises(ValueError):
                frequency(CATALOG, counts, hits)
        for rate in (-1, np.inf, np.nan, True, 1, 2):
            with self.assertRaises(ValueError):
                filtering(CATALOG, rate)

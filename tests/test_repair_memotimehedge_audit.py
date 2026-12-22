import unittest
from itertools import combinations

import numpy as np
from rtm_repair_memopair_support import infer, table
from rtm_repair_memotimehedge_audit import audit


def _pairs(sim, observed):
    """Find the best unordered pair first, and only then a separating state."""
    rules = table()
    pairs = list(combinations(range(8), 2))
    result = []
    for peaks in infer(sim, observed)["peaks"]:
        p = np.exp(16 * peaks[[0, 2]])
        p /= p.sum(axis=1, keepdims=True)
        rows = []
        for i, j in pairs:
            a, b = p[:, i] + p[:, j]
            rows.append((min(a, b), a, b, (a + b) / 2))
        best = np.max(rows, axis=0)
        chosen = []
        for column, value in enumerate(best):
            k = next(k for k, row in enumerate(rows) if value - row[column] <= 1e-12)
            i, j = pairs[k]
            state = np.flatnonzero(rules[i] != rules[j])[0]
            if rules[i, state]:
                i, j = j, i
            chosen.append((state, i, j, rows[k][0], value))
        result.append(chosen)
    return np.array(result)


class TimeHedgeAuditTests(unittest.TestCase):
    def test_enumeration_agrees_with_28_unordered_pairs(self):
        rng = np.random.default_rng(8326)
        sim = rng.uniform(-1, 0.8, (48, 80))
        sim[np.arange(48), rng.integers(80, size=48)] = 1
        observed = rng.integers(2, size=(48, 80, 8))
        observed[:24] = table()[rng.integers(8, size=(24, 80))]
        expected = _pairs(sim, observed)
        z = audit(sim, observed)
        np.testing.assert_array_equal(z["choice"], expected[..., 0])
        np.testing.assert_array_equal(z["pick"], expected[..., 1:3])
        np.testing.assert_allclose(z["guarantee"], expected[..., 3], rtol=0, atol=1e-14)
        np.testing.assert_allclose(z["opt"], expected[..., 4], rtol=0, atol=1e-14)
        self.assertTrue(np.any(z["pick"][:, 1] != z["pick"][:, 2]))
        self.assertTrue(np.all(z["guarantee"][:, :1] >= z["guarantee"] - 1e-12))

    def test_equal_support_assigns_rule_one_to_response_zero(self):
        z = audit(np.zeros((1, 80)), np.zeros((1, 80, 8), dtype=int))
        np.testing.assert_array_equal(z["pick"], np.tile([1, 0], (1, 4, 1)))
        np.testing.assert_array_equal(z["choice"], np.zeros((1, 4), dtype=int))
        np.testing.assert_array_equal(z["guarantee"], np.full((1, 4), 0.25))
        np.testing.assert_array_equal(z["opt"], z["guarantee"])

    def test_near_tie_preserves_actual_maximum(self):
        ids = np.arange(80) % 8
        observed = np.tile(table()[ids], (2, 1, 1))
        sim = np.zeros((2, 80))
        sim[:, ids < 2] = [[-1e-13], [-1e-9]]
        z = audit(sim, observed)
        np.testing.assert_array_equal(z["pick"][0], np.tile([1, 0], (4, 1)))
        np.testing.assert_array_equal(z["pick"][1], np.tile([3, 2], (4, 1)))
        self.assertTrue(np.all(z["opt"][0] > z["guarantee"][0]))
        self.assertTrue(np.all(z["opt"][0] <= z["guarantee"][0] + 1e-12))

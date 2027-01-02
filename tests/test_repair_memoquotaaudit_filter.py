"""Exact short-history enumeration and pre-audit controls on synthetic bits."""

import unittest
from fractions import Fraction
from itertools import product

import numpy as np
from rtm_repair_memoquotaaudit_filter import _decision, infer


def audits(histories):
    """Encode prescribed matches using nonconstant preferred, flag and past bits."""
    n, steps = len(histories), len(histories[0])
    row, tick = np.indices((n, steps))
    preferred = row % 2
    flag = (row + tick) % 2
    past = (row // 2 + tick // 2) % 2
    receipt = (past ^ flag) ^ (1 - np.asarray(histories))
    return np.stack((tick % 2, preferred, flag, past, receipt), axis=-1).astype(np.int8)


def enumerate_paths(history):
    total = common = Fraction()
    normal = [Fraction(), Fraction()]
    for chains in (1, 2):
        # Independently enumerate the initial states and all later flips.
        for path in product((0, 1), repeat=chains * (len(history) + 1)):
            state = list(path[:chains])
            weight = Fraction(1, 2 ** (chains + 1))
            for t, match in enumerate(history):
                direction = state[t % chains]
                weight *= Fraction(7 if direction == match else 1, 8)
                for j in range(chains):
                    flip = path[(t + 1) * chains + j]
                    state[j] ^= flip
                    weight *= Fraction(1 if flip else 7, 8)
            total += weight
            if chains == 1:
                common += weight
            for j in range(2):
                if state[j % chains]:
                    normal[j] += weight
    return float(common / total), [float(v / total) for v in normal]


class Filter(unittest.TestCase):
    def test_exact_paths(self):
        histories = list(product((0, 1), repeat=3))
        result = infer(audits(histories))
        self.assertEqual(result["shared"].shape, (8, 4))
        self.assertEqual(result["posterior"].shape, (8, 4, 2))
        self.assertEqual(result["choices"].shape, (8, 4, 2, 6))
        self.assertEqual(result["choices"].dtype.kind, "i")
        for i, history in enumerate(histories):
            for t in range(4):
                shared, normal = enumerate_paths(history[:t])
                self.assertAlmostEqual(result["shared"][i, t], shared, places=13)
                np.testing.assert_allclose(
                    result["posterior"][i, t], normal, rtol=0, atol=1e-13
                )
                for j, p in enumerate(normal):
                    local = history[j:t:2]
                    expected = [
                        1,
                        0,
                        2 * local[-1] - 1 if local else 0,
                        2 * history[t - 1] - 1 if t else 0,
                        int(p > 0.5) - int(p < 0.5),
                        int(p > 0.625) - int(p < 0.375),
                    ]
                    np.testing.assert_array_equal(result["choices"][i, t, j], expected)

    def test_causality_and_independent_streams(self):
        x = audits([(1, 1, 0, 1, 0), (0, 0, 1, 0, 1)])
        original = x.copy()
        baseline = infer(x)
        np.testing.assert_array_equal(x, original)
        for tick in range(5):
            altered = x.copy()
            altered[0, tick:, 4] ^= 1
            later = infer(altered)
            prefix = infer(x[:, :tick])
            for name, values in baseline.items():
                np.testing.assert_array_equal(values[1], later[name][1])
                np.testing.assert_array_equal(
                    values[:, : tick + 1], later[name][:, : tick + 1]
                )
                np.testing.assert_array_equal(values[:, : tick + 1], prefix[name])
            self.assertNotEqual(
                baseline["posterior"][0, tick + 1, tick % 2],
                later["posterior"][0, tick + 1, tick % 2],
            )
        equivalent = x.copy()
        equivalent[..., 1:4] ^= 1
        for name, values in infer(equivalent).items():
            np.testing.assert_array_equal(values, baseline[name])

    def test_transition_and_no_history(self):
        out = infer(np.empty((1, 0, 5), dtype=int))
        np.testing.assert_array_equal(out["choices"][0, 0], [[1, 0, 0, 0, 0, 0]] * 2)
        np.testing.assert_array_equal(out["shared"], 0.5)
        np.testing.assert_array_equal(out["posterior"], 0.5)
        out = infer(audits([(1,), (0,)]).astype(np.uint8))
        np.testing.assert_array_equal(out["shared"], 0.5)
        np.testing.assert_array_equal(
            out["posterior"][:, 1], [[50 / 64, 41 / 64], [14 / 64, 23 / 64]]
        )
        np.testing.assert_array_equal(out["choices"][:, 1, :, 2], [[1, 0], [-1, 0]])

    def test_boundaries(self):
        for margin in (0, 0.125):
            lo, hi = 0.5 - margin, 0.5 + margin
            p = np.array([lo - 2e-12, lo - 1e-12, lo, hi, hi + 1e-12, hi + 2e-12])
            np.testing.assert_array_equal(_decision(p, margin), [-1, 0, 0, 0, 0, 1])

    def test_invalid_receipts(self):
        x = audits([(1, 0, 1)])
        for bad in (x[0], x[:, :, :4], x.astype(float), x.astype(bool)):
            with self.assertRaises(ValueError):
                infer(bad)
        for field in range(5):
            bad = x.copy()
            bad[0, 1, field] = -1
            with self.assertRaises(ValueError):
                infer(bad)
        x[0, 1, 0] = 0
        with self.assertRaises(ValueError):
            infer(x)

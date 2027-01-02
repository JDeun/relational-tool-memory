"""Independent R5772 replay from completed observations and development bits only."""

import hashlib
import unittest
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "research" / "results"
DEV = ROOT / "rtm-autoresearch-5768-rounding-budget.npz"
SAVED = ROOT / "rtm-autoresearch-5772-rounding-reliability.npz"
DEV_SHA = "78de803a59fe91c63aa40f3fa0b23bd5828f3865256f31edb943cfaea0d5f0a0"
RATES = np.array([0.5, 0.9, 0.99])


def _direct(matches):
    """Predict the next match after one transition beyond the latest observation."""
    n = len(matches)
    distribution = np.full((n, 3), 1 / 3)
    for observed in matches.T:
        distribution *= np.where(observed[:, None], RATES, 1 - RATES)
        distribution /= distribution.sum(axis=1, keepdims=True)
        distribution = 0.925 * distribution + 0.025
    beta = [(1 + matches[:, -w:].sum(axis=1)) / (2 + w) for w in (4, 8, 16, 32)]
    return np.vstack(
        (np.broadcast_to(RATES[:, None], (3, n)), *beta, distribution @ RATES)
    )


def _costs(bits):
    """Solve the three target policies using integer support masks and exact risks."""
    # R5768 columns use integer representatives 0, 1, 2, 5 in this order.
    index = {(True, 0): 0, (False, 1): 1, (False, 0): 2, (True, 1): 3}
    columns = [sum(int(b) << k for k, b in enumerate(row)) for row in bits.T]
    targets = Counter()
    for sign, d, f in product(
        (0, 1), (10, 11, 12, 15, 94, 95, 109, 110), (125, 375, 500, 625, 875)
    ):
        j = 12 * sign + 3 * index[d % 10 in (0, 5), d % 2] + (f >= 500) + (f > 500)
        targets[columns[j]] += 1
    probes = tuple(dict.fromkeys(columns))

    def by_old(odds, old):
        def mass(s):
            return s.bit_count() + (odds - 1) * (s >> old & 1)

        @cache
        def plan(s, remaining):
            total = mass(s)
            variance = sum(
                count * mass(s & mask) * mass(s & ~mask)
                for mask, count in targets.items()
            )
            best = (Fraction(variance, 80 * total), 0, -1)
            if remaining:
                for j, mask in enumerate(probes):
                    yes = s & mask
                    if yes == 0 or yes == s:
                        continue
                    a = plan(yes, remaining - 1)
                    b = plan(s ^ yes, remaining - 1)
                    best = min(
                        best,
                        (Fraction(total, 50) + a[0] + b[0], total + a[1] + b[1], j),
                    )
            return best

        for current in range(8):
            support = 255
            calls = 0
            while calls < 3:
                choice = plan(support, 3 - calls)[2]
                if choice < 0:
                    break
                mask = probes[choice]
                support &= mask if mask >> current & 1 else ~mask
                calls += 1
            # Count the surviving mass that would disagree with this current mode.
            errors = sum(
                count * mass(support & (~mask if mask >> current & 1 else mask)) ** 2
                for mask, count in targets.items()
            )
            yield Fraction(calls, 50) + Fraction(errors, 80 * mass(support) ** 2)

    loss = np.array([[list(by_old(w, old)) for old in range(8)] for w in (7, 63, 693)])
    same = np.eye(8, dtype=bool)
    return np.stack((loss[:, same].mean(1), loss[:, ~same].mean(1))).astype(float)


def _choose(p, costs):
    return (p[..., None] * costs[0] + (1 - p[..., None]) * costs[1]).argmin(axis=-1)


class TestReliabilityReference(unittest.TestCase):
    def test_single_informative_probe(self):
        # All probes expose the same parity. The first two policies inspect once,
        # while the third skips and predicts a parity change with probability 4/700.
        bits = np.tile((np.arange(8) % 2)[:, None], (1, 24))
        costs = _costs(bits)
        np.testing.assert_allclose(costs[:, :2], 0.02)
        q = 4 / 700
        np.testing.assert_allclose(
            costs[:, 2], [q**2, (3 * q**2 + 4 * (1 - q) ** 2) / 7]
        )

    def test_filter_by_exhaustive_short_paths(self):
        outcomes = np.array(list(product((0, 1), repeat=3)))
        joint = np.zeros((8, 3))
        for path in product(range(3), repeat=4):
            p = RATES[list(path[:3])]
            likelihood = np.where(outcomes, p, 1 - p).prod(axis=1)
            turns = np.count_nonzero(np.diff(path))
            joint[:, path[3]] += likelihood * 0.95 ** (3 - turns) * 0.025**turns / 3
        expected = (joint @ RATES) / joint.sum(1)
        np.testing.assert_allclose(_direct(outcomes)[-1], expected, rtol=0, atol=1e-14)

    def test_window_and_tie(self):
        matches = np.ones((1, 32), dtype=int)
        matches[:, -4:] = 0
        np.testing.assert_allclose(
            _direct(matches)[3:7, 0], [1 / 6, 5 / 10, 13 / 18, 29 / 34]
        )
        costs = np.array([[1, 0, 0.5], [0, 1, 0.5]])
        np.testing.assert_array_equal(_choose(np.array([0, 0.5, 1]), costs), [0, 0, 1])


class TestReliabilityArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not SAVED.is_file():
            raise unittest.SkipTest("R5772 predictions have not been archived")
        if hashlib.sha256(DEV.read_bytes()).hexdigest() != DEV_SHA:
            raise AssertionError("Unexpected R5768 development archive")
        with np.load(DEV, allow_pickle=False) as f:
            cls.bits = f["bits"]
            cls.codes = cls.bits[:, f["fixed"]]
        with np.load(SAVED, allow_pickle=False) as f:
            cls.v = {
                key: f[key]
                for key in (
                    "x",
                    "badX",
                    "probabilities",
                    "badProbabilities",
                    "restoredProbabilities",
                    "choices",
                    "badChoices",
                    "restoredChoices",
                )
            }

    def test_signatures_and_same_position_correction(self):
        x, bad = self.v["x"], self.v["badX"]
        possible = set(map(tuple, self.codes))
        self.assertEqual(len(possible), 8)
        for observations in (x, bad):
            self.assertEqual(observations.dtype, np.uint8)
            self.assertEqual(observations.shape, (2048, 32, 9))
            left, right = observations[..., :4], observations[..., 4:8]
            for signature in (left, right):
                self.assertTrue(set(map(tuple, signature.reshape(-1, 4))) <= possible)
            np.testing.assert_array_equal(
                observations[..., 8], np.all(left == right, axis=2)
            )
        np.testing.assert_array_equal(bad[:, -1, 8], 1 - x[:, -1, 8])
        index = {tuple(code): i for i, code in enumerate(self.codes)}
        old = np.array([index[tuple(code)] for code in x[:, -1, :4]])
        alternate = (old + x[:, -1, 8]) % 8
        np.testing.assert_array_equal(bad[:, -1, 4:8], self.codes[alternate])
        restored = bad.copy()
        restored[:, -1, 4:] = x[:, -1, 4:]
        np.testing.assert_array_equal(restored, x)

    def test_direct_predictions_and_all_decisions(self):
        v = self.v
        costs = _costs(self.bits)
        for name, forecasts, actions in (
            ("x", "probabilities", "choices"),
            ("badX", "badProbabilities", "badChoices"),
            ("x", "restoredProbabilities", "restoredChoices"),
        ):
            p, a = v[forecasts], v[actions]
            self.assertEqual(p.shape, (3, 12, 2048))
            self.assertEqual(a.shape, p.shape)
            self.assertEqual(p.dtype.kind, "f")
            self.assertIn(a.dtype.kind, "iu")
            self.assertTrue(np.all((p >= 0) & (p <= 1)))
            expected = _direct(v[name][:, :, 8])
            np.testing.assert_allclose(
                p[:, :8], np.broadcast_to(expected, p[:, :8].shape), rtol=0, atol=1e-7
            )
            np.testing.assert_array_equal(a, _choose(p, costs))

    def test_candidate_change_and_restore(self):
        v = self.v
        shift = np.abs(v["badProbabilities"][:, 8] - v["probabilities"][:, 8])
        self.assertTrue((shift.max(axis=1) > 0).all())
        np.testing.assert_allclose(
            v["restoredProbabilities"], v["probabilities"], rtol=0, atol=1e-6
        )
        np.testing.assert_array_equal(v["restoredChoices"], v["choices"])

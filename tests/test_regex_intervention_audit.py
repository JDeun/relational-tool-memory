"""R5781. Exact decision-tree audit using only the development response table."""

import unittest
from fractions import Fraction as F
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np

ARCHIVE = (
    Path(__file__).resolve().parents[1]
    / "research/results/rtm-autoresearch-5781-regex-discovery.npz"
)
RATES = (F(1, 2), F(9, 10), F(99, 100))


def _planner(rows, weights, fee=F(1, 50)):
    """Minimize conditional Brier plus cost, then expected probes, then column."""
    width = len(rows[0])

    @cache
    def solve(survivors, left):
        total = sum(weights[i] for i in survivors)
        ones = [sum(weights[i] for i in survivors if rows[i][j]) for j in range(width)]
        stop = sum(m * (total - m) for m in ones) / (width * total**2)
        best = (stop, F(0), -1)
        if left:
            for j, mass in enumerate(ones):
                if mass == 0 or mass == total:
                    continue
                risk, count = fee, F(1)
                for bit, branch in ((0, total - mass), (1, mass)):
                    keep = tuple(i for i in survivors if rows[i][j] == bit)
                    future, steps, _ = solve(keep, left - 1)
                    risk += branch * future / total
                    count += branch * steps / total
                best = min(best, (risk, count, j))
        return best

    return solve


def _reconstruct(dev):
    """Infer the clusters and traverse every reachable branch independently."""
    rows = [tuple(map(int, row)) for row in dev]
    signatures = sorted(set(rows))
    if len(signatures) != 8:
        raise AssertionError("Expected eight distinct signature clusters")
    modes = tuple(range(8))
    weights = np.empty((3, 8, 8))
    queries = np.full((3, 8, 8, 3), -1, dtype=np.int64)
    replies = np.full_like(queries, -1)
    posterior = np.empty((3, 8, 8, 8))
    forecast = np.empty((3, 8, 8, 7))
    for a, rate in enumerate(RATES):
        for old in modes:
            prior = tuple(rate if j == old else (1 - rate) / 7 for j in modes)
            weights[a, old] = prior
            solve = _planner(signatures, prior)
            for current in modes:
                visible = modes
                for step in range(3):
                    # The action has access only to the surviving signatures.
                    action = solve(visible, 3 - step)[2]
                    if action < 0:
                        break
                    reply = signatures[current][action]
                    queries[a, old, current, step] = action
                    replies[a, old, current, step] = reply
                    visible = tuple(
                        j for j in visible if signatures[j][action] == reply
                    )
                mass = sum(prior[j] for j in visible)
                post = tuple(prior[j] / mass if j in visible else F(0) for j in modes)
                posterior[a, old, current] = post
                forecast[a, old, current] = [
                    sum(post[j] for j in visible if signatures[j][col])
                    for col in range(7)
                ]
    return {
        "signatures": np.asarray(signatures, dtype=np.uint8),
        "labels": np.array([signatures.index(row) for row in rows]),
        "weights": weights,
        "queries": queries,
        "replies": replies,
        "posterior": posterior,
        "forecast": forecast,
    }


def _audit(data):
    dev = data["dev"]
    np.testing.assert_equal(dev.shape, (24, 7))
    np.testing.assert_equal(dev.dtype, np.dtype("uint8"))
    np.testing.assert_array_equal(dev <= 1, True)
    for key, expected in _reconstruct(dev).items():
        actual = data[key]
        np.testing.assert_equal(actual.shape, expected.shape)
        if key in ("weights", "posterior", "forecast"):
            np.testing.assert_equal(actual.dtype, np.dtype("float64"))
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
        else:
            if key == "signatures":
                np.testing.assert_equal(actual.dtype, np.dtype("uint8"))
            elif actual.dtype.kind != "i":
                raise AssertionError(f"Expected signed {key} indices")
            np.testing.assert_array_equal(actual, expected)


class SyntheticRegexAudit(unittest.TestCase):
    def test_exact_cost_tie_and_column_tie(self):
        rows = ((0,) * 7, (1,) * 7)
        weights = (F(1, 2), F(1, 2))
        self.assertEqual(_planner(rows, weights)((0, 1), 3), (F(1, 50), 1, 0))
        tied = _planner(rows, weights, F(1, 4))
        self.assertEqual(tied((0, 1), 3), (F(1, 4), 0, -1))
        self.assertEqual(tied((1,), 3), (0, 0, -1))

    def test_no_constant_query_and_fractional_pending_risk(self):
        rows = ((0, 0, 0), (0, 1, 0), (0, 1, 1))
        solve = _planner(rows, (F(1), F(1), F(1)))
        self.assertEqual(solve((0, 1, 2), 0), (F(4, 27), 0, -1))
        self.assertEqual(solve((0, 1, 2), 2), (F(1, 30), F(5, 3), 1))
        self.assertEqual(solve((1, 2), 1), (F(1, 50), 1, 2))

    def test_replay_signatures_padding_and_undetected_prior(self):
        code = np.array(list(product((0, 1), repeat=3)), dtype=np.uint8)
        inputs = code[:, [0, 1, 2, 0, 1, 2, 0]]
        dev = np.tile(inputs[::-1], (3, 1))
        expected = _reconstruct(dev)
        np.testing.assert_array_equal(
            expected["labels"], np.tile(np.arange(7, -1, -1), 3)
        )
        np.testing.assert_array_equal(expected["signatures"], inputs)
        np.testing.assert_array_equal(expected["queries"][2], -1)
        np.testing.assert_array_equal(expected["replies"][2], -1)
        np.testing.assert_array_equal(
            expected["posterior"][2, 0, 3], expected["weights"][2, 0]
        )
        np.testing.assert_allclose(expected["forecast"], expected["posterior"] @ inputs)
        _audit({"dev": dev, **expected})
        for key, array in expected.items():
            with self.subTest(field=key):
                altered = array.copy()
                altered.flat[-1] += 1
                with self.assertRaises(AssertionError):
                    _audit({"dev": dev, **expected, key: altered})


class ArchivedRegexAudit(unittest.TestCase):
    def test_dev_table_and_all_policies(self):
        if not ARCHIVE.is_file():
            self.skipTest("R5781 development archive is not yet available")
        with np.load(ARCHIVE, allow_pickle=False) as data:
            _audit(data)

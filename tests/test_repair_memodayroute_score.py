"""A synthetic matched source process and a complete mock scoring panel."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayroute_score as scoring
from rtm_repair_memodaythird_plan import plan


def _tool_world(seed, streams, length):
    rng = np.random.default_rng(seed + 2)
    good = rng.integers(2, size=streams // 4)
    flips = rng.random((streams // 4, length - 1))
    draws = rng.random((2, streams, length))
    stale = np.empty_like(draws, dtype=bool)
    for t in range(length):
        if t:
            good ^= flips[:, t - 1] < 0.04
        for tool in range(2):
            rate = np.where(good == tool, 0.02, 0.98)
            stale[tool, :, t] = draws[tool, :, t] < np.repeat(rate, 4)
    return stale.reshape(2, -1)


class RouteScore(unittest.TestCase):
    def test_draws_shared_across_routes_and_prefix_layout(self):
        n = 8 * 7
        selected = np.arange(n) % 28 < 7
        route = np.full((3, n), -1, int)
        route[:, selected] = np.array([1, 0, 1])[:, None]
        actual = scoring._sources(311, 8, 7, route, selected)
        expected = _tool_world(311, 8, 7)[[1, 0, 1]] & selected
        np.testing.assert_array_equal(actual, expected)
        route[1, 7] = 0
        with self.assertRaises(ValueError):
            scoring._sources(311, 8, 7, route, selected)
        route[1, 7] = -1
        route[1, 0] = -1
        with self.assertRaises(ValueError):
            scoring._sources(311, 8, 7, route, selected)

    def test_reconstruct_and_validate_receipts_and_branch_statistics(self):
        n = 8192
        zeros = np.zeros(n, dtype=int)
        panel = {
            "a": np.zeros((n, 4, 8), int),
            "h": np.zeros((n, 8), int),
            "item": np.full(n, 4),
            "korean": np.arange(n) % 2,
            "probes": np.tile([0, 1], (n, 1)),
            "receipts": np.zeros((n, 2), int),
            "previous": np.where(np.arange(n) % 64, 0, -1),
        }
        panel["h"][:, 4] = 1
        panel["h"][::2, 2] = 1
        panel.update(plan(panel, 64))
        selected = panel["selected"][0]
        routes = np.stack([zeros, 1 - zeros, np.arange(n) % 2])
        routes[:, ~selected] = -1
        stale = _tool_world(137, 128, 64)[routes, np.arange(n)] & selected
        changed = stale & (np.arange(n) % 2 == 0)
        extra = np.where(selected, changed, -1)[:, None].astype(np.int64)
        observations = {
            "route": routes,
            "extra": extra,
            "trust": (~stale & selected).astype(float),
            "fixed": np.broadcast_to(selected * 0.5, (3, n)),
        }
        f = np.full((3, n, 4), 0.25)
        frozen = {
            "choice": np.zeros((3, 2, 3, n, 36), np.int8),
            "filter": f,
            "trainExtra": np.repeat(f[:, None], 3, axis=1),
            "testExtra": np.repeat(f[:, None], 3, axis=1),
        }
        bank = {100: panel, 101: observations, 104: frozen}
        data = SimpleNamespace(
            read=bank.__getitem__,
            PINS={i: str(i) for i in bank},
            MODELS=("A", "B"),
            TEST=(137, 128, 64, 0.05, 0.05, 0.95),
            REG="synthetic",
        )
        world = {
            "a": panel["a"],
            "h": panel["h"],
            "y": np.zeros((n, 4, 8), int),
            "b": zeros,
        }
        with (
            patch.object(scoring.matrix, "simulate", return_value=world),
            patch.object(
                scoring.store,
                "_schedule",
                return_value=(zeros, panel["item"], panel["korean"]),
            ),
            patch.object(scoring, "_regimes", return_value=(zeros, np.arange(n) % 16)),
            patch.object(
                scoring,
                "plan",
                return_value={"first": zeros, "second": np.ones((n, 4), int)},
            ),
        ):
            meta, score = scoring.evaluate(data, 100)
            self.assertEqual(meta["run"], 105)
            self.assertEqual(meta["branchSeed"], 850904)
            np.testing.assert_array_equal(score["stale"], stale)
            np.testing.assert_array_equal(score["changed"], changed)
            np.testing.assert_array_equal(score["counts"], score["branch_counts"][:, 0])
            np.testing.assert_array_equal(score["branch_brierGain"], np.full(3, 0.25))
            self.assertEqual(score["branch_interval"].shape, (3, 7, 2, 14, 2))
            self.assertEqual(score["branch_calibrated"].shape, (3,))
            observations["extra"][0, 0, selected] ^= 1
            with self.assertRaises(AssertionError):
                scoring.evaluate(data, 100)

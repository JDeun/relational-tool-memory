"""Replay R5769 using only the frozen development response matrix."""

import hashlib
import unittest
from functools import cache
from itertools import combinations, product
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "research" / "results"
DEVELOPMENT = RESULTS / "rtm-autoresearch-5768-rounding-budget.npz"
PREDICTIONS = RESULTS / "rtm-autoresearch-5769-rounding-predictions.npz"
DEV_SHA = "78de803a59fe91c63aa40f3fa0b23bd5828f3865256f31edb943cfaea0d5f0a0"
ALL = (1 << 8) - 1
TOL = 1e-12


def _mapping():
    # The development integer representatives in order are 0, 1, 2, 5.
    position = {(True, 0): 0, (False, 1): 1, (False, 0): 2, (True, 1): 3}
    for sign, whole, part in product(
        (0, 1), (10, 11, 12, 15, 94, 95, 109, 110), (125, 375, 500, 625, 875)
    ):
        integer = position[whole % 10 in (0, 5), whole % 2]
        yield 12 * sign + 3 * integer + (part >= 500) + (part > 500)


def _planner(bits):
    masks = [sum(int(b) << i for i, b in enumerate(col)) for col in bits.T]

    @cache
    def plan(weights, support, depth):
        # Integer units: one wrong mode costs 50 and one probe costs 1.
        active = [w for i, w in enumerate(weights) if support >> i & 1]
        mass = sum(active)
        best = (50 * (mass - max(active)), 0, -1)
        if depth:
            for col, mask in enumerate(masks):
                yes = support & mask
                if yes and yes != support:
                    a = plan(weights, yes, depth - 1)
                    b = plan(weights, support ^ yes, depth - 1)
                    best = min(best, (mass + a[0] + b[0], mass + a[1] + b[1], col))
        return best

    return masks, plan


class TestRoundingTransferAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not PREDICTIONS.is_file():
            raise unittest.SkipTest("R5769 predictions have not been archived")
        if hashlib.sha256(DEVELOPMENT.read_bytes()).hexdigest() != DEV_SHA:
            raise AssertionError("The R5768 response table archive changed")
        with np.load(DEVELOPMENT, allow_pickle=False) as dev:
            cls.bits = dev["bits"].astype(int)
            cls.fixed = dev["fixed"]
        with np.load(PREDICTIONS, allow_pickle=False) as saved:
            cls.v = {
                k: saved[k]
                for k in (
                    "pairs",
                    "history",
                    "queries",
                    "replies",
                    "posterior",
                    "forecast",
                    "lookup",
                    "corrupted",
                    "restored",
                    "corruptedPosterior",
                    "restoredPosterior",
                )
            }

    def test_grid_and_transfer(self):
        v = self.v
        for name, shape in {
            "pairs": (64, 2),
            "history": (64, 4),
            "queries": (64, 6, 3),
            "replies": (64, 6, 3),
            "lookup": (80,),
        }.items():
            self.assertEqual(v[name].shape, shape)
            self.assertIn(v[name].dtype.kind, "iu")
        for name, shape in {
            "posterior": (64, 6, 8),
            "forecast": (64, 6, 80),
            "corrupted": (64, 80),
            "restored": (64, 80),
            "corruptedPosterior": (64, 8),
            "restoredPosterior": (64, 8),
        }.items():
            a = v[name]
            self.assertEqual(a.shape, shape)
            self.assertEqual(a.dtype.kind, "f")
            self.assertTrue(np.all((a >= -TOL) & (a <= 1 + TOL)))
        self.assertEqual(set(map(tuple, v["pairs"])), set(product(range(8), repeat=2)))
        np.testing.assert_array_equal(v["lookup"], list(_mapping()))
        np.testing.assert_array_equal(
            v["history"], self.bits[v["pairs"][:, 0]][:, self.fixed]
        )
        np.testing.assert_allclose(
            v["forecast"],
            v["posterior"] @ self.bits[:, list(_mapping())],
            atol=TOL,
            rtol=0,
        )

    def test_actions_use_only_observable_prefix_and_bayes_update(self):
        v = self.v
        masks, plan = _planner(self.bits)
        fixed = max(
            combinations(range(24), 3),
            key=lambda subset: len(set(map(tuple, self.bits[:, subset]))),
        )
        self.assertEqual(len(set(map(tuple, self.bits[:, fixed]))), 7)
        history_to_old = {
            tuple(line): i for i, line in enumerate(self.bits[:, self.fixed])
        }
        self.assertEqual(len(history_to_old), 8)
        # Each of seven alternative modes receives weight 1 except in old-only.
        for row, history in enumerate(v["history"]):
            old = history_to_old[tuple(history)]
            for arm, (budget, odds) in enumerate(
                ((0, 1), (3, 1), (3, 1), (2, 63), (3, 63), (3, 693))
            ):
                weights = tuple(odds if i == old else 1 for i in range(8))
                support = 1 << old if arm == 0 else ALL
                for step in range(3):
                    query = -1
                    if step < budget:
                        query = (
                            fixed[step]
                            if arm == 2
                            else plan(weights, support, budget - step)[2]
                        )
                    self.assertEqual(
                        v["queries"][row, arm, step], query, (row, arm, step)
                    )
                    if query == -1:
                        budget = step
                        self.assertEqual(v["replies"][row, arm, step], -1)
                        continue
                    # Consult the current mode only AFTER independently choosing this query.
                    reply = self.bits[v["pairs"][row, 1], query]
                    self.assertEqual(v["replies"][row, arm, step], reply)
                    support &= masks[query] if reply else ALL ^ masks[query]
                    self.assertNotEqual(support, 0)
                mass = np.array(
                    [w if support >> i & 1 else 0 for i, w in enumerate(weights)]
                )
                np.testing.assert_allclose(
                    v["posterior"][row, arm], mass / mass.sum(), rtol=0, atol=TOL
                )

    def test_last_observation_replacement(self):
        v = self.v
        signatures = self.bits[:, list(_mapping())]
        self.assertEqual(len(set(map(tuple, signatures))), 8)
        changes = 0
        for row, (_, current) in enumerate(v["pairs"]):
            queries = v["queries"][row, 1]
            self.assertTrue(np.all((queries >= 0) & (queries < 24)))
            self.assertEqual(len(set(queries)), 3)
            records = dict(zip(queries, v["replies"][row, 1], strict=True))
            last = queries[-1]
            for name in ("corrupted", "restored"):
                records[last] ^= 1
                matches = [
                    i
                    for i, line in enumerate(self.bits)
                    if all(line[q] == b for q, b in records.items())
                ]
                self.assertEqual(len(matches), 1)
                mode = matches[0]
                np.testing.assert_allclose(
                    v[name + "Posterior"][row], np.eye(8)[mode], rtol=0, atol=TOL
                )
                np.testing.assert_allclose(
                    v[name][row], signatures[mode], rtol=0, atol=TOL
                )
                if name == "corrupted":
                    self.assertNotEqual(mode, current)
                    changes += int(
                        np.any(np.abs(v[name][row] - v["forecast"][row, 1]) > TOL)
                    )
                else:
                    self.assertEqual(mode, current)
                    np.testing.assert_allclose(
                        v["posterior"][row, 1],
                        v["restoredPosterior"][row],
                        rtol=0,
                        atol=TOL,
                    )
                    np.testing.assert_allclose(
                        v[name][row], v["forecast"][row, 1], rtol=0, atol=TOL
                    )
        self.assertGreater(changes, 0)

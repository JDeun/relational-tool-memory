"""Counterfactual path addresses and actual receipts must agree exactly."""

import unittest
from itertools import product

import numpy as np
import rtm_repair_memodaytree_check as check
import rtm_repair_memodaytree_plan as plan
import rtm_repair_memodaytree_policy as policy
import rtm_repair_memodaytree_score as score
import rtm_repair_memodaytree_store as store
import rtm_repair_memomatrix_data as sql


class PlanningTest(unittest.TestCase):
    def test_counterfactual_mapping(self):
        rng = np.random.default_rng(14)
        paths = np.array([v for v in product(range(4), repeat=4) if v[0] != v[2]])
        raw = {"codes": paths, "logits": rng.normal(size=(3, len(paths), 3, 4))}
        pred = policy.predictions(raw, 3)
        for ix, codes in enumerate(paths):
            np.testing.assert_array_equal(
                pred[(slice(None), *codes)], raw["logits"][:, ix].argmax(-1)
            )
        raw["codes"] = paths[::-1]
        with self.assertRaises(AssertionError):
            policy.predictions(raw, 3)

    def test_two_interventions_on_disjoint_fixtures(self):
        n = 12
        a, h = sql.public(924, n)
        item = 4 + np.arange(n) % 4
        d = {"a": a, "h": h, "item": item}
        plans = []
        rng = np.random.default_rng(10)
        for _ in range(2):
            pred = rng.integers(4, size=(n, 4, 4, 4, 4, 3), dtype=np.int8)
            candidate = plan.solve(a, h, item, pred)
            self.assertTrue(check.verify(a, h, item, pred, candidate))
            self.assertTrue((candidate["value"] <= candidate["value"][:, 1:2]).all())
            plans.append(
                {**candidate, "predictions": pred, "off": np.zeros(n, dtype=np.int64)}
            )
        table = {k: np.stack([v[k] for v in plans]) for k in plans[0]}
        reads = store.execute(924, a, h, table["first"], table["second"])
        result = score.choose(d, table, reads)
        offers = sql.simulate(924, n, True)["y"]
        for m, r, f, p in np.ndindex(result.shape[:-1]):
            i = table["first"][m, r, p]
            x = offers[r, f, i]
            j = table["second"][m, r, p, x]
            y = offers[r, f, j]
            np.testing.assert_array_equal(
                result[m, r, f, p],
                np.r_[
                    table["predictions"][m, r, i, x, j, y],
                    table["best"][m, r, i, x, j, y],
                    h[r, item[r]],
                    0,
                ],
            )
        reads["probes"][0, 0, 0, 0, 1] = reads["probes"][0, 0, 0, 0, 0]
        with self.assertRaises(ValueError):
            score.choose(d, table, reads)

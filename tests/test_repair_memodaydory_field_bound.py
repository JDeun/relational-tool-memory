"""Tiny counterfactual row sets with independent exhaustive scoring."""

import json
import unittest
from itertools import product

import numpy as np
from rtm_repair_memodaydory_field_bound import envelope


def _fixture():
    y = np.zeros((8, 8), bool)
    return (
        y,
        y.copy(),
        y.copy(),
        {"first": y.copy()},
        np.arange(64).reshape(8, 8),
        y.copy(),
    )


def _oracle(y, selected, default, controls):
    slots = np.argwhere(selected & (default != y))
    minimum = None
    best = None
    keep = [np.arange(8) != i for i in range(9)]
    for mask in product((False, True), repeat=len(slots)):
        candidate = default.copy()
        for flip, (s, i) in zip(mask, slots, strict=True):
            if flip:
                candidate[s, i] = y[s, i]
        gaps = []
        for subset in keep:
            count = int((candidate[subset] == y[subset]).sum())
            other = max(int((c[subset] == y[subset]).sum()) for c in controls.values())
            gaps.append(count - other)
        if min(gaps) > 0:
            minimum = sum(mask) if minimum is None else min(minimum, sum(mask))
        if all(mask):
            best = gaps
    return minimum, best


class FieldBoundTest(unittest.TestCase):
    def test_strict_wins_must_survive_omission(self):
        y, chosen, base, d, rows, pending = _fixture()
        base[:2, :3] = True
        d["first"][:] = base
        chosen[0] = True
        self.assertFalse(envelope(y, chosen, base, d, rows, pending)["possible"])
        chosen[1, 1] = True
        r = envelope(y, chosen, base, d, rows, pending)
        self.assertTrue(r["possible"])
        self.assertEqual(r["minimumFixes"], 2)
        self.assertEqual(r["minimumFixesByScenario"], [1, 1, 0, 0, 0, 0, 0, 0])
        self.assertEqual(r["bestHits"], 62)
        self.assertEqual(r["bestGap"], 4)
        self.assertEqual(r["bestOmissionGaps"], [1, 3, 4, 4, 4, 4, 4, 4])

    def test_reselect_best_control_after_omission(self):
        y, chosen, base, d, rows, pending = _fixture()
        d["first"][0, 0] = True
        d["first"][1, 1] = True
        d["second"] = y.copy()
        d["second"][4, :3] = True
        r = envelope(y, chosen, base, d, rows, pending)
        self.assertEqual(r["bestGap"], 2)
        self.assertEqual(r["bestOmissionGaps"][4], 0)
        self.assertEqual(r["direct"]["first"]["bestOmissionGaps"][4], 2)
        self.assertFalse(r["possible"])
        self.assertIsNone(r["minimumFixes"])
        del d["second"]
        self.assertEqual(envelope(y, chosen, base, d, rows, pending)["minimumFixes"], 0)

    def test_physical_order_independent_of_accuracy(self):
        y, chosen, base, d, rows, pending = _fixture()
        rows = rows.T.astype(np.uint64)
        chosen[0, 1:4] = True
        chosen[1, 2] = True
        pending[:, :3] = True
        r = envelope(y, chosen, base, d, rows, pending)
        self.assertEqual(r["pendingByBatch"], [8, 8, 8, 0, 0, 0, 0, 0])
        self.assertEqual(r["maxDropsByBatch"], [0, 1, 2, 0, 0, 0, 0, 0])
        self.assertEqual(r["minimumPendingByBatch"], [8, 7, 6, 0, 0, 0, 0, 0])
        self.assertIsNone(r["minimumFixes"])
        self.assertFalse(r["possible"])

    def test_small_exhaustive_oracle(self):
        rng = np.random.default_rng(408)
        for size in range(9):
            y = rng.random((8, 8)) < 0.5
            base = y.copy()
            chosen = np.zeros_like(y)
            indices = rng.permutation(64)
            base.flat[indices[:10]] ^= True
            chosen.flat[indices[:size]] = True
            controls = {}
            for j in range(3):
                c = y.copy()
                c.flat[rng.permutation(64)[: 8 + j]] ^= True
                controls[str(j)] = c
            result = envelope(y, chosen, base, controls, indices.reshape(8, 8), ~chosen)
            json.dumps(result, allow_nan=False)
            minimum, gaps = _oracle(y, chosen, base, controls)
            self.assertEqual(result["minimumFixes"], minimum)
            self.assertEqual(result["possible"], minimum is not None)
            self.assertEqual(result["bestOmissionGaps"], gaps[:8])
            self.assertEqual(result["bestGap"], gaps[8])
            if minimum is not None:
                fixed = base.copy()
                for s, count in enumerate(result["minimumFixesByScenario"]):
                    cells = np.flatnonzero(chosen[s] & (base[s] != y[s]))[:count]
                    fixed[s, cells] = y[s, cells]
                self.assertEqual(int((fixed != base).sum()), minimum)
                self.assertEqual(_oracle(y, np.zeros_like(y), fixed, controls)[0], 0)

    def test_invalid_inputs(self):
        args = _fixture()
        for index, bad in (
            (0, None),
            (1, args[1][:7]),
            (2, args[2].astype(int)),
            (3, {}),
            (3, {"bad": args[0][0]}),
            (4, args[4] % 63),
            (4, args[4].astype(float)),
            (5, args[5].ravel()),
        ):
            modified = list(args)
            modified[index] = bad
            with self.assertRaises(ValueError):
                envelope(*modified)


if __name__ == "__main__":
    unittest.main()

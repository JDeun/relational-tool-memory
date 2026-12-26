"""Synthetic timing and energy brackets for two tasks and two backbones."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayoverhead_policy as policy


def fixture():
    rng = np.random.default_rng(12)
    records = {}
    for base, shape, key in ((8765, (2, 6), "pred"), (8815, (4,), "timedPred")):
        records[base + 3] = {"target": rng.integers(8, size=(64, 4))}
        for model in range(2):
            start = rng.integers(10000, 20000, size=(*shape, 8))
            end = start + rng.integers(1, 800, size=start.shape)
            records[base + model] = {
                key: rng.integers(8, size=(*shape, 64, 4)),
                "wallMs": rng.integers(1, 300, size=(*shape, 64)) / 2,
                "mJ": np.stack((start, end), axis=-1),
            }
    return records


def report(records):
    pins = {k: str(k) for k in records}
    with (
        patch.object(policy.data, "SEED", 131),
        patch.object(policy.data, "PINS", pins),
        patch.object(
            policy.serve, "read", side_effect=lambda n: records[n] if n < 8800 else None
        ),
        patch.object(
            policy.push, "read", side_effect=lambda n: records[n] if n >= 8800 else None
        ),
    ):
        return policy.report()


class OverheadPolicyTest(unittest.TestCase):
    def test_all_methods_and_template_sums(self):
        records = fixture()
        meta, out = report(records)
        self.assertEqual(meta["run"], 8820)
        self.assertEqual(meta["sources"], [str(n) for n in sorted(records)])
        self.assertEqual(set(out), {"draws", "overhead", "hits", "wall", "energy"})
        for key in ("hits", "wall", "energy"):
            self.assertEqual(out[key].shape, (5, 2, 2, 8))
        np.testing.assert_array_equal(out["overhead"], [0, 25, 100, 500])
        np.testing.assert_array_equal(
            out["draws"], np.random.default_rng(131).integers(8, size=(4096, 8))
        )
        for row, model, method, template in np.ndindex(5, 2, 2, 8):
            base = 8765 if row < 2 else 8815
            record = records[base + model]
            arm = ((4, 0), (4, 2), (3, 0), (3, 1), (3, 2))[row][method]
            idx = (1, arm) if row < 2 else (arm,)
            pred = record["pred" if row < 2 else "timedPred"][idx]
            target = records[base + 3]["target"]
            policies = range(template * 8, 8 * (template + 1))
            hits = sum(pred[i, j] == target[i, j] for i in policies for j in range(4))
            elapsed = sum(record["wallMs"][idx][i] for i in policies)
            before, after = record["mJ"][idx][template]
            key = (row, model, method, template)
            self.assertEqual(out["hits"][key], hits)
            self.assertEqual(out["wall"][key], elapsed)
            self.assertEqual(out["energy"][key], (after - before) / 1000 if arm else -1)

    def test_invalid_energy_is_local_and_pair_is_shared(self):
        records = fixture()
        raw = records[8816]
        raw["mJ"] = raw["mJ"].astype(float)
        raw["mJ"][3, :4] = [[-1, 1], [3, 3], [5, 2], [4, np.nan]]
        _, out = report(records)
        np.testing.assert_array_equal(out["energy"][2:, 1, 0, :4], -1)
        self.assertTrue((out["energy"][2:, 1, 0, 4:] > 0).all())
        self.assertTrue((out["energy"][2:, 0, 0] > 0).all())
        self.assertTrue((out["energy"][3:, 1, 1] > 0).all())
        np.testing.assert_array_equal(out["energy"][[0, 2], :, 1], -1)

    def test_excludes_sequential_and_unused_arms(self):
        records = fixture()
        _, original = report(records)
        for model in range(2):
            for values in records[8765 + model].values():
                values[0] = 1
                values[1, [1, 3, 5]] = 2
        _, changed = report(records)
        for key in original:
            np.testing.assert_array_equal(original[key], changed[key])

    def test_reject_malformed_timings_outcomes_and_brackets(self):
        records = fixture()
        records[8815]["wallMs"][2, 0] = 0
        with self.assertRaises(ValueError):
            report(records)
        records = fixture()
        records[8766]["pred"][1, 4, 23, 0] = 8
        with self.assertRaises(ValueError):
            report(records)
        records = fixture()
        records[8765]["mJ"] = records[8765]["mJ"][:, :, :7]
        with self.assertRaises(ValueError):
            report(records)

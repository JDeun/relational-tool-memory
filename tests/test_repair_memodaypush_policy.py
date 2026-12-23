"""Synthetic prediction locks with no service labels, tokenizers or models."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaypush_policy as policy


def fixture():
    rng = np.random.default_rng(921)
    future = np.stack([rng.permutation(8).reshape(4, 2) for _ in range(64)])
    raw = [
        {
            "scores": rng.integers(-3, 4, size=(64, 9, 4, 8)).astype(np.float32),
            "mathScores": rng.integers(-2, 3, size=(64, 9, 8)).astype(np.float32),
        }
        for _ in range(2)
    ]
    return [{"future": future}, {"choice": rng.integers(2, size=64)}, *raw]


def run(records):
    pins = {n: str(n) for n in range(8813, 8817)}
    with (
        patch.object(policy.data, "PINS", pins),
        patch.object(policy.data, "read", side_effect=lambda n: records[n - 8813]),
    ):
        return policy.report()


class PushPolicyTest(unittest.TestCase):
    def test_full_panel_and_independent_reference(self):
        records = fixture()
        meta, locked = run(records)
        self.assertEqual(meta["run"], 8817)
        self.assertEqual(meta["sources"], [str(n) for n in range(8813, 8817)])
        self.assertEqual(set(locked), {"pred", "contrast", "arithmetic", "source"})
        self.assertEqual(locked["pred"].shape, (2, 64, 9, 4))
        self.assertEqual(locked["contrast"].shape, (2, 64, 2, 4))
        self.assertEqual(locked["arithmetic"].shape, (2, 64, 9))
        np.testing.assert_array_equal(locked["source"], records[1]["choice"])
        for values in locked.values():
            self.assertEqual(values.dtype, np.int64)
        for m, raw in enumerate(records[2:]):
            for i, j in np.ndindex(64, 4):
                candidates = sorted(records[0]["future"][i, j].tolist())
                scores = raw["scores"][i, :, j].tolist()
                expected = [
                    max(candidates, key=branch.__getitem__) for branch in scores
                ]
                np.testing.assert_array_equal(locked["pred"][m, i, :, j], expected)
                for bit in (0, 1):
                    margin = [
                        a - b
                        for a, b in zip(scores[1 + bit], scores[2 - bit], strict=True)
                    ]
                    answer = max(candidates, key=margin.__getitem__)
                    self.assertEqual(locked["contrast"][m, i, bit, j], answer)
            for i, branch in np.ndindex(64, 9):
                row = raw["mathScores"][i, branch].tolist()
                self.assertEqual(
                    locked["arithmetic"][m, i, branch], row.index(max(row))
                )

    def test_label_order_and_source_do_not_enter_decoder(self):
        records = fixture()
        _, before = run(records)
        records[0]["future"] = records[0]["future"][..., ::-1]
        records[1]["choice"] ^= 1
        _, after = run(records)
        for key in ("pred", "contrast", "arithmetic"):
            np.testing.assert_array_equal(before[key], after[key])
        np.testing.assert_array_equal(before["source"], 1 - after["source"])

    def test_ties_precision_and_unavailable_digits(self):
        records = fixture()
        records[0]["future"][:] = [7, 1]
        raw = records[2]
        raw["scores"].fill(0)
        raw["mathScores"].fill(0)
        raw["scores"][..., 5] = 1e9
        raw["scores"][:, 1, 0, [1, 7]] = 2**25
        raw["scores"][:, 2, 0, 1] = 1
        _, result = run(records)
        np.testing.assert_array_equal(result["pred"][0], 1)
        np.testing.assert_array_equal(result["contrast"][0, :, 0, 0], 7)
        np.testing.assert_array_equal(result["contrast"][0, :, 1, 0], 1)
        np.testing.assert_array_equal(result["contrast"][0, :, :, 1:], 1)
        np.testing.assert_array_equal(result["arithmetic"][0], 0)

    def test_invalid_inputs(self):
        for field in ("scores", "mathScores"):
            records = fixture()
            records[2][field].flat[1] = np.nan
            with self.assertRaises(ValueError):
                run(records)
        records = fixture()
        records[1]["choice"][0] = 2
        with self.assertRaises(ValueError):
            run(records)
        records = fixture()
        records[0]["future"][0, 0] = 3
        with self.assertRaises(ValueError):
            run(records)
        records = fixture()
        records[3]["scores"] = records[3]["scores"][:, :8]
        with self.assertRaises(ValueError):
            run(records)

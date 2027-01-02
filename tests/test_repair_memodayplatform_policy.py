"""Synthetic counterfactual platform allocations and branch readout checks."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayplatform_policy as policy


def fixture():
    rng = np.random.default_rng(773)
    future = np.stack([rng.permutation(8) for _ in range(64)]).reshape(64, 4, 2)
    choice = rng.integers(2, size=(3, 64))
    paired = rng.random((3, 3, 8, 8)).argsort(-1) < 3
    raw = [
        {
            "scores": rng.integers(-3, 4, size=(64, 9, 4, 8)).astype(np.float32),
            "mathScores": rng.integers(-2, 3, size=(64, 9, 8)).astype(np.float32),
        }
        for _ in range(2)
    ]
    return [
        {"future": future},
        {"choice": choice, "paired": paired.reshape(3, 3, 64)},
        *raw,
    ]


def run(records):
    pins = {i: str(i) for i in range(8826, 8830)}
    with (
        patch.object(policy.data, "PINS", pins),
        patch.object(policy.data, "read", side_effect=lambda n: records[n - 8826]),
        patch.object(policy.data, "labels", side_effect=AssertionError("Outcome leak")),
    ):
        return policy.report()


class PlatformPolicyTest(unittest.TestCase):
    def test_all_methods_and_both_rebuilt_rows(self):
        records = fixture()
        meta, out = run(records)
        self.assertEqual(meta["run"], 8830)
        self.assertEqual(meta["sources"], [str(n) for n in range(8826, 8830)])
        self.assertEqual(
            set(out), {"pred", "native", "contrast", "rebuild", "arithmetic"}
        )
        self.assertEqual(out["pred"].shape, (2, 3, 8, 64, 4))
        for m, raw in enumerate(records[2:]):
            np.testing.assert_array_equal(
                out["arithmetic"][m], raw["mathScores"].argmax(-1)
            )
            for p, j in np.ndindex(64, 4):
                digits = records[0]["future"][p, j].tolist()
                scores = raw["scores"][p, :, j].tolist()

                def pick(a, b=None, digits=digits, scores=scores):
                    return max(
                        sorted(digits),
                        key=lambda k: (
                            scores[a][k] - (scores[b][k] if b is not None else 0)
                        ),
                    )

                native = [pick(a) for a in range(9)]
                contrast = [pick(1, 2), pick(2, 1)]
                rebuilt = [pick(5, 6), pick(7, 8)]
                np.testing.assert_array_equal(out["native"][m, p, :, j], native)
                np.testing.assert_array_equal(out["contrast"][m, p, :, j], contrast)
                np.testing.assert_array_equal(out["rebuild"][m, p, :, j], rebuilt)
                for r in range(3):
                    bit = int(records[1]["choice"][r, p])
                    flags = records[1]["paired"][r, :, p]
                    single = native[1 + bit]
                    pair = contrast[bit]
                    expected = [
                        digits[bit],
                        *(pair if flag else single for flag in flags),
                        pick(3 + bit, 4 - bit) if flags[2] else native[3 + bit],
                        pick(0, 0) if flags[2] else native[0],
                        single,
                        pair,
                    ]
                    np.testing.assert_array_equal(out["pred"][m, r, :, p, j], expected)

    def test_choice_order_does_not_relabel_rebuilt_cache_pairs(self):
        records = fixture()
        _, initial = run(records)
        records[1]["choice"] ^= 1
        _, changed = run(records)
        for key in ("native", "contrast", "rebuild", "arithmetic"):
            np.testing.assert_array_equal(initial[key], changed[key])
        self.assertTrue((changed["pred"][:, :, 0] != initial["pred"][:, :, 0]).all())

    def test_float64_subtraction_and_identical_blanks(self):
        records = fixture()
        records[0]["future"][:] = [7, 2]
        records[1]["choice"].fill(0)
        scores = records[2]["scores"]
        scores.fill(0)
        scores[..., 0] = 1e9
        scores[:, 0, :, 7] = 1
        for row in (1, 3, 5, 7):
            scores[:, row, :, [2, 7]] = 2**25
            scores[:, row + 1, :, 2] = 1
        _, out = run(records)
        np.testing.assert_array_equal(out["contrast"][0, :, 0], 7)
        np.testing.assert_array_equal(out["contrast"][0, :, 1], 2)
        np.testing.assert_array_equal(out["rebuild"][0], 7)
        masks = records[1]["paired"][:, 2]
        np.testing.assert_array_equal(out["pred"][0, :, 5, :, 0], np.where(masks, 2, 7))
        np.testing.assert_array_equal(out["pred"][0, :, 4, :, 0], np.where(masks, 7, 2))

    def test_malformed_assignments_or_scores(self):
        records = fixture()
        records[1]["choice"][1, 0] = 2
        with self.assertRaises(ValueError):
            run(records)
        records = fixture()
        records[1]["paired"][0, 1, :8] = False
        with self.assertRaises(ValueError):
            run(records)
        records = fixture()
        records[2]["scores"][0, 3, 1, 1] = np.nan
        with self.assertRaises(ValueError):
            run(records)

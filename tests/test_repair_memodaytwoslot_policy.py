"""Synthetic checks of the two-slot policy lock."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaytwoslot_policy as lock


def panel(seed=63):
    rng = np.random.default_rng(seed)
    return {
        "scores": rng.normal(size=(64, 20, 4, 2, 2)).astype(np.float32),
        "mathScores": rng.normal(size=(64, 20, 8)).astype(np.float32),
        "cosine": rng.uniform(-1, 1, (32, 20, 2, 2)).astype(np.float32),
    }


def margin(x):
    (a, b), (c, d) = x.tolist()
    return (a - b) - (c - d)


class TwoSlotPolicyTest(unittest.TestCase):
    def test_both_domains_use_product_then_sport_and_distinct_cuts(self):
        median = np.arange(64, dtype=np.float64).reshape(2, 2, 2, 8) / 8 - 4
        records = {8905: {"median": median}, 8906: panel(), 8907: panel(146)}
        pins = {n: str(n) for n in records}
        with (
            patch.object(lock.data, "PINS", pins),
            patch.object(lock.data, "read", side_effect=records.__getitem__),
            patch.object(
                lock.data, "labels", side_effect=AssertionError("Outcome leak")
            ),
        ):
            meta, out = lock.report()
        self.assertEqual(meta["run"], 8908)
        self.assertEqual(meta["sources"], list(pins.values()))
        expected_shapes = {
            "margins": (2, 64, 5, 4, 4),
            "pred": (2, 64, 5, 4, 4),
            "common": (2, 64, 5, 4, 4),
            "rebuild": (2, 64, 3, 4),
            "arithmetic": (2, 64, 20),
            "route": (2, 32, 20, 2),
        }
        self.assertEqual(set(out), set(expected_shapes))
        for key, shape in expected_shapes.items():
            self.assertEqual(out[key].shape, shape)
            self.assertEqual(
                out[key].dtype, np.float64 if key == "margins" else np.int64
            )
        for model in range(2):
            raw = records[8906 + model]
            np.testing.assert_array_equal(
                out["arithmetic"][model], raw["mathScores"].argmax(-1)
            )
            np.testing.assert_array_equal(
                out["route"][model], raw["cosine"][..., 1] > raw["cosine"][..., 0]
            )
            for p, j in np.ndindex(64, 4):
                cuts = median[model, p // 32, p % 2]
                states = [margin(x) for x in raw["scores"][p, :, j]]
                for code, (product, sport) in enumerate(np.ndindex(2, 2)):
                    k = 2 * product + sport
                    for m, state in enumerate((k, k + 4, k + 8, k + 12, 16)):
                        index = (model, p, m, code, j)
                        value = states[state]
                        threshold = cuts[(2, 3, 1, 2, 1)[m]]
                        self.assertEqual(out["margins"][index], value)
                        self.assertEqual(out["pred"][index], value > threshold)
                        self.assertEqual(out["common"][index], value > cuts[2])
                np.testing.assert_array_equal(
                    out["rebuild"][model, p, :, j], np.greater(states[17:], cuts[2])
                )

    def test_raw_route_including_ties_has_no_effect_on_answers(self):
        raw = panel()
        median = np.zeros((2, 2, 8))
        raw["cosine"].fill(0.25)
        a = lock.policy(*raw.values(), median)
        raw["cosine"][..., 1] = 0.5
        b = lock.policy(*raw.values(), median)
        np.testing.assert_array_equal(a["route"], 0)
        np.testing.assert_array_equal(b["route"], 1)
        for key in ("margins", "pred", "common", "rebuild", "arithmetic"):
            np.testing.assert_array_equal(a[key], b[key])

    def test_float64_and_strict_threshold(self):
        raw = panel()
        raw["scores"][:] = [[2**25, 0], [2**25, 1]]
        median = np.ones((2, 2, 8))
        out = lock.policy(*raw.values(), median)
        np.testing.assert_array_equal(out["margins"], 1)
        for key in ("pred", "common", "rebuild"):
            np.testing.assert_array_equal(out[key], 0)
        median[..., 2] = np.nextafter(1.0, 0.0)
        out = lock.policy(*raw.values(), median)
        np.testing.assert_array_equal(out["pred"][:, [0, 3]], 1)
        np.testing.assert_array_equal(out["pred"][:, [1, 2, 4]], 0)
        for key in ("common", "rebuild"):
            np.testing.assert_array_equal(out[key], 1)

    def test_reject_bad_inputs(self):
        median = np.zeros((2, 2, 8))
        for k in range(4):
            arrays = [*panel().values(), median.copy()]
            arrays[k].flat[0] = np.nan
            with self.assertRaises(ValueError):
                lock.policy(*arrays)
            arrays[k] = arrays[k][1:]
            with self.assertRaises(ValueError):
                lock.policy(*arrays)

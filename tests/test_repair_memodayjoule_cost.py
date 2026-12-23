"""Synthetic block energy, timing scope, request counts and reader parity."""

import unittest

import numpy as np
import rtm_repair_memodayjoule_cost as cost
from test_repair_memodaygain_cost import fixture as base


def fixture():
    raw, target, parity = base()
    raw["secondCount"][2] = 0
    raw["timedMask"][:, 2] = False
    raw["forwards"][:, 2] = 1
    raw["tokenCount"][:, 2] = np.arange(1, 33) * 8
    raw["timedPred"][8:, 3] = raw["timedPred"][8:, 0]
    raw["plan"] = np.array([[0, 1, 3, 2], [1, 3, 2, 0], [3, 2, 0, 1], [2, 0, 1, 3]])
    energy = np.empty((4, 4, 2), dtype=np.int64)
    counter = 2**55 + 7
    for b, row in enumerate(raw["plan"]):
        for a in row:
            start = counter + int(b % 2) * 13
            counter = start + (b + 1) * (a + 2) * 1000 + 1
            energy[b, a] = [start, counter]
    raw["mJ"] = energy
    # Vary the overhead so the averaged watts must use the summed spans.
    wall = raw["time"][:, :, 0].reshape(4, 8, 4).sum(1)
    raw["spanNs"] = np.rint(wall * 1e6).astype(np.int64) + np.arange(4)[:, None] * 10**8
    return raw, target, parity


class JouleCost(unittest.TestCase):
    def test_joules_and_weighted_power_exclude_counter_gaps(self):
        raw, target, parity = fixture()
        parity[2] = False
        out = cost.summarize(raw, target, parity)
        blocks = np.arange(1, 5)[:, None] * np.arange(2, 6) + 0.001
        joules = blocks.sum(0)
        np.testing.assert_allclose(out["blockJ"], blocks)
        np.testing.assert_allclose(out["joules"], joules)
        np.testing.assert_allclose(out["joulesPerRequest"], joules / 256)
        np.testing.assert_allclose(
            out["joulesPerCorrect"], joules / [256, 128, 256, 192]
        )
        span_seconds = raw["spanNs"].sum(0) * 1e-9
        np.testing.assert_allclose(out["averageWatts"], joules / span_seconds)
        self.assertFalse(
            np.allclose(out["averageWatts"], joules * 1000 / out["wallSum"])
        )
        np.testing.assert_array_equal(out["valid"], [True, True, False, True])
        np.testing.assert_array_equal(
            out["blockHits"],
            64 * np.array([[1, 0, 1, 0], [1, 0, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]]),
        )
        np.testing.assert_array_equal(out["hits"], [256, 128, 256, 192])
        np.testing.assert_array_equal(out["cpuMs"], 2)
        np.testing.assert_array_equal(out["peakMiB"], 3)
        np.testing.assert_array_equal(out["incrementMiB"], 1)
        np.testing.assert_allclose(
            out["rps"], 256000 / (528 * np.array([21, 20, 42, 10]))
        )
        np.testing.assert_allclose(
            out["correctPerSecond"], out["rps"] * [1, 0.5, 1, 0.75]
        )
        np.testing.assert_array_equal(out["forwards"], [64, 64, 32, 64])
        np.testing.assert_array_equal(
            out["tokenCount"], 528 * np.array([10, 10, 8, 16])
        )

    def test_changed_queue_and_rotation(self):
        for field, idx, value in (
            ("mJ", (0, 0, 0), 0),
            ("mJ", (1, 1, 0), 3),
            ("mJ", (0, 2, 0), 5),
            ("mJ", (2, 2, 1), 2),
            ("spanNs", (0, 1), 0),
            ("plan", (3, 2), 0),
            ("calls", (), 2303),
            ("timedPred", (2, 0, 1), 8),
            ("secondCount", 2, 1),
            ("timedMask", (0, 2, 0), True),
            ("time", (2, 3, 0), np.nan),
            ("time", (5, 2, 2), 0.5),
            ("forwards", (3, 2), 0),
            ("forwards", (3, 0), 1),
            ("forwards", (3, 3), 16),
            ("tokenCount", (3, 3), 45),
            ("tokenCount", (3, 2), 39),
            ("tokenCount", (3, 1), 41),
        ):
            with self.subTest(field=field, idx=idx):
                args = fixture()
                args[0][field][idx] = value
                for fn in (cost.summarize, cost.recount):
                    with self.assertRaises(ValueError):
                        fn(*args)

    def test_strict_counter_increments_and_span_in_nanoseconds(self):
        for kind in ("short", "idle", "rollback", "swap", "float", "negative"):
            with self.subTest(kind=kind):
                raw, target, parity = fixture()
                if kind == "short":
                    raw["spanNs"][0, 2] -= 1
                elif kind == "idle":
                    raw["mJ"][2, 0, 1] = raw["mJ"][2, 0, 0]
                elif kind == "rollback":
                    raw["mJ"][0, 2, 0] = raw["mJ"][0, 3, 1] - 1
                elif kind == "swap":
                    raw["timedOrder"][0, 0] ^= 1
                elif kind == "float":
                    raw["mJ"] = raw["mJ"].astype(float)
                else:
                    raw["spanNs"][3, 0] = -1
                with self.assertRaises(ValueError):
                    cost.summarize(raw, target, parity)

    def test_no_correct_response(self):
        args = fixture()
        args[0]["timedPred"][:, 3] = args[0]["timedPred"][:, 0] ^ 1
        for fn in (cost.summarize, cost.recount):
            with self.assertRaises(ValueError):
                fn(*args)

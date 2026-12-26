"""Synthetic service accounting with controlled latency and energy boundaries."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayservice_score as score

eq = np.testing.assert_array_equal


def fixture():
    target = np.arange(512).reshape(16, 32) % 2
    pred = np.broadcast_to(target, (2, 4, 16, 32)).copy()
    pred[:, :, :, 0] ^= 1
    rows = []
    for _ in range(2):
        wall = np.full((4, 16), 100.0)
        wall[1] = 80
        energy = np.full((4, 16, 2), 2**54, dtype=np.int64)
        energy[..., 1] += 31
        rows.append(
            {
                "wallMs": wall,
                "firstMs": np.tile(np.arange(5.0, 21.0), (4, 1)),
                "observeMs": np.ones((4, 16)),
                "routeMs": np.full((4, 16), 0.5),
                "cpuMs": wall / 4,
                "peakExtra": np.tile(np.arange(16), (4, 1)),
                "tokens": np.full((4, 16, 32), 12),
                "early": np.tile(target, (4, 1, 1)),
                "mJ": energy,
            }
        )
    return rows, {"pred": pred}, target


class ServiceScoreTest(unittest.TestCase):
    def test_measured_totals_and_interpolated_first_latency(self):
        raw, lock, target = fixture()
        seeds = np.arange(16)
        records = {8980: {"seeds": seeds}, 8982: raw[0], 8983: raw[1], 8984: lock}
        pins = {n: str(n) for n in records}
        with (
            patch.object(score.data, "PINS", pins),
            patch.object(score.data, "read", side_effect=records.__getitem__),
            patch.object(
                score.data, "labels", return_value={"target": target}
            ) as labels,
        ):
            meta, out = score.report()
        labels.assert_called_once_with(seeds)
        self.assertEqual(meta["run"], 8985)
        self.assertEqual(meta["sources"], list(pins.values()))
        self.assertEqual(len(out), 13)
        for k, v in out.items():
            self.assertEqual(v.shape, (2,) if k == "efficient" else (2, 4))
        eq(out["efficient"], True)
        eq(out["hits"], 496)
        eq(out["wallMs"], [[1600, 1280, 1600, 1600]] * 2)
        eq(out["cpuMs"], out["wallMs"] / 4)
        eq(out["first"], 12.5)
        eq(out["p95"], 19.25)
        eq(out["observe"], 1)
        eq(out["route"], 0.5)
        eq(out["peak"], 15)
        eq(out["tokens"], 6144)
        eq(out["early"], 256)
        eq(out["joulesPerCorrect"], 0.001)
        eq(out["goodput"], 496000 / out["wallMs"])

    def test_each_comparison_required_and_speed_ties_fail(self):
        for path in (2, 3):
            for key in ("hits", "wallMs", "firstMs", "peakExtra", "mJ"):
                rows, lock, target = fixture()
                if key == "hits":
                    lock["pred"][0, path, 0, 0] ^= 1
                    rows[0]["mJ"][path, 0, 1] += 1
                elif key == "wallMs":
                    rows[0][key][path] = rows[0][key][1]
                else:
                    rows[0][key][path].flat[-1] -= 1
                with self.subTest(path=path, key=key):
                    out = score.summarize(rows, lock, target)
                    eq(out["efficient"], [False, True])

    def test_reject_invalid_telemetry_and_undefined_rates(self):
        for k, v in (
            ("wallMs", np.nan),
            ("firstMs", 101),
            ("observeMs", -1),
            ("routeMs", np.inf),
            ("cpuMs", -1),
            ("peakExtra", -1),
            ("tokens", 0),
            ("early", 2),
            ("mJ", -1),
            ("mJ", 2**54 + 31),
        ):
            rows, lock, target = fixture()
            rows[0][k].flat[0] = v
            with self.subTest(field=k), self.assertRaises(ValueError):
                score.summarize(rows, lock, target)
        rows, lock, target = fixture()
        lock["pred"][1, 0] = 1 - target
        with self.assertRaises(ValueError):
            score.summarize(rows, lock, target)

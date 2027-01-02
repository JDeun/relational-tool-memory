"""Synthetic end-to-end timing and energy replay."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayservice_score as score
import rtm_repair_memodayservice_verify as verify


def capture():
    wall = np.full((4, 16), 100.0)
    wall[1] = 80
    return {
        "wallMs": wall,
        "firstMs": np.tile(np.arange(19, 3, -1, dtype=float), (4, 1)),
        "observeMs": np.full((4, 16), 1.5),
        "routeMs": np.full((4, 16), 0.5),
        "cpuMs": wall * 0.25,
        "peakExtra": np.full((4, 16), 1000),
        "tokens": np.full((4, 16, 32), 11),
        "early": np.tile([0, 1], (4, 16, 16)),
        "mJ": np.tile([800, 1050], (4, 16, 1)),
    }


class ServiceVerifyTest(unittest.TestCase):
    def setUp(self):
        self.raw = [capture(), capture()]
        self.truth = np.arange(512).reshape(16, 32) % 2
        self.lock = {"pred": np.tile(self.truth, (2, 4, 1, 1))}
        self.raw[1]["wallMs"][3] = 80

    def test_report_uses_both_comparisons(self):
        expected = score.summarize(self.raw, self.lock, self.truth)
        inputs = {
            8980: {"seeds": np.arange(16)},
            8982: self.raw[0],
            8983: self.raw[1],
            8984: self.lock,
            8985: expected,
        }
        with (
            patch.object(verify.data, "read", side_effect=inputs.__getitem__),
            patch.object(verify.data, "PINS", {i: str(i) for i in inputs}),
            patch.object(verify.data, "labels", return_value={"target": self.truth}),
        ):
            meta, out = verify.report()
        self.assertEqual(meta["run"], 8986)
        self.assertEqual(out["verified"], 13)
        np.testing.assert_array_equal(out["efficient"], [True, False])
        self.assertEqual(expected["p95"][0, 1], 18.25)
        self.assertEqual(expected["first"][0, 1], 11.5)
        self.assertEqual(expected["joulesPerCorrect"][0, 1], 4 / 512)

    def test_detect_every_corrupted_metric(self):
        self.lock["pred"][1, 0, 3, :4] ^= 1
        self.raw[0]["peakExtra"][2, 13] -= 1
        self.raw[0]["mJ"][1, 2, 1] += 1
        expected = score.summarize(self.raw, self.lock, self.truth)
        out = verify.check(self.raw, self.lock, self.truth, expected)
        np.testing.assert_array_equal(out["efficient"], False)
        for key, value in expected.items():
            with self.subTest(key=key):
                changed = ~value if key == "efficient" else value + 1
                with self.assertRaisesRegex(AssertionError, key):
                    verify.check(
                        self.raw, self.lock, self.truth, expected | {key: changed}
                    )

    def test_incomplete_capture(self):
        expected = score.summarize(self.raw, self.lock, self.truth)
        for key, index, value in (
            ("mJ", (1, 4), [500, 500]),
            ("mJ", (2, 6), [-1, 2]),
            ("observeMs", (1, 2), 200),
            ("wallMs", (2, 1), np.nan),
            ("early", (1, 1, 3), 2),
        ):
            with self.subTest(key=key):
                first = capture()
                first[key][index] = value
                with self.assertRaises(ValueError):
                    verify.check([first, self.raw[1]], self.lock, self.truth, expected)
        self.lock["pred"][1, 1] ^= 1
        with self.assertRaises(ValueError):
            verify.check(self.raw, self.lock, self.truth, expected)

"""Independent R9030 examples with one bank, unequal worlds and exact counters."""

import unittest

import numpy as np
import rtm_repair_memodayrate_verify as audit


def capture():
    energy = np.tile([2**54, 2**54 + 1000], (5, 4, 1))
    setup = np.tile([2**54, 2**54 + 513], (5, 1))
    setup[0] = 0
    latency = np.tile(np.arange(1, 129).repeat(8), (5, 1))
    latency[4] = np.arange(1, 1025)
    return {
        "wallMs": np.array(
            [[5500] * 4, [1000, 2000, 3000, 4000], [5000] * 4, [5000] * 4, [5250] * 4],
            dtype=float,
        ),
        "setupMs": np.array([0, 1000, 1000, 1000, 1000], dtype=float),
        "peak": np.tile([50, 60, 90, 70], (5, 1)),
        "setupPeak": np.array([0, 200, 70, 100, 110]),
        "mJ": energy,
        "setupMJ": setup,
        "latency": latency.reshape(5, 4, 256) / 100,
    }


class RateAuditTest(unittest.TestCase):
    def setUp(self):
        self.raw = [capture(), capture()]
        self.target = np.arange(1024).reshape(4, 64, 4) % 2
        pred = np.tile(self.target, (2, 5, 1, 1, 1))
        pred[:, [0, 2, 3], 0, :2] ^= 1
        self.lock = {"pred": pred}
        hits = np.tile([1016, 1024, 1016, 1016, 1024], (2, 1))
        ms = np.tile([22000.0, 11000.0, 21000.0, 21000.0, 22000.0], (2, 1))
        self.expected = {
            "hits": hits,
            "ms": ms,
            "peak": np.tile([90, 200, 90, 100, 110], (2, 1)),
            "rate": 1000 * hits / ms,
            "unit": np.array([4, 4.513, 4.513, 4.513, 4.513]) / hits,
            "p95": np.tile([1.22, 1.22, 1.22, 1.22, 9.7285], (2, 1)),
            "flips": 1024 - hits,
            "passed": np.ones(2, dtype=bool),
            "unique": np.ones(2, dtype=bool),
        }

    def check(self):
        return audit.check(self.raw, self.lock, self.target, self.expected)

    def test_boundaries_and_exact_counter_subtraction(self):
        self.check()
        self.raw[1]["setupMJ"][1, 1] += 1
        self.expected["unit"][1, 1] = 4.514 / 1024
        self.expected["passed"][1] = False
        self.check()
        self.raw[0]["wallMs"][4, 3] -= 1
        self.expected["ms"][0, 4] -= 1
        self.expected["rate"][0, 4] = 1024000 / 21999
        self.expected["passed"][0] = False
        self.check()

    def test_hits_tolerance_and_flips_against_internal(self):
        for m, loss in enumerate((4, 5)):
            self.lock["pred"][m, 1, 0].flat[:loss] ^= 1
            self.expected["hits"][m, 1] -= loss
            self.expected["flips"][m] = [8 - loss, 0, 8 - loss, 8 - loss, loss]
            self.expected["rate"][m, 1] = (1024 - loss) / 11
            self.expected["unit"][m, 1] = 4.513 / (1024 - loss)
            self.raw[m]["wallMs"][4, 0] += 1000
            self.raw[m]["setupMJ"][4, 1] += 1000
            self.expected["ms"][m, 4] = 23000
            self.expected["rate"][m, 4] = 1024 / 23
            self.expected["unit"][m, 4] = 5.513 / 1024
        self.expected["unique"][:] = False
        self.expected["passed"][1] = False
        self.check()

    def test_corrupt_telemetry(self):
        for key, pos, invalid in (
            ("mJ", (3, 0, 1), 2**54),
            ("setupMJ", (0, 1), 1),
            ("setupMs", (4,), 0),
            ("setupPeak", (0,), 1),
            ("peak", (2, 2), -1),
            ("wallMs", (3, 3), np.nan),
            ("latency", (3, 2, 0), 0.12345),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.raw[1] = capture()
                self.raw[1][key][pos] = invalid
                self.check()

    def test_reject_modified_score_fields(self):
        for key, v in self.expected.items():
            with self.subTest(key=key), self.assertRaisesRegex(AssertionError, key):
                corrupt = ~v if v.dtype.kind == "b" else v + 1
                audit.check(
                    self.raw, self.lock, self.target, self.expected | {key: corrupt}
                )

    def test_invalid_shapes_and_missing_scores(self):
        with self.assertRaises(ValueError):
            audit.check(self.raw, self.lock, self.target[:1], self.expected)
        with self.assertRaises(ValueError):
            audit.check(self.raw, self.lock, self.target, {})
        self.lock["pred"][0, 3] = 1 - self.target
        with self.assertRaisesRegex(ValueError, "zero hits"):
            self.check()

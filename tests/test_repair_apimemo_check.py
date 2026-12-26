"""Synthetic reconstruction and tamper tests for all 25 anonymous-call paths."""

import unittest

import numpy as np
from rtm_repair_apimemo_check import physical


def _fixture():
    rng = np.random.default_rng(7440)
    lengths = rng.integers(64, 85, 128)
    positions = np.column_stack(
        (rng.integers(2, 9, 128), rng.integers(31, 41, 128), np.zeros(128, dtype=int))
    )
    positions[:, 2] = positions[:, 1] + 18
    values = np.arange(32 * 2 * 3 * 18).reshape(32, 2, 3, 18) + 1000
    base = rng.integers(1, 100, (128, 84))
    base[np.arange(84)[None, :] >= lengths[:, None]] = -1
    inputs = np.tile(base, (25, 1, 1))
    # Each pair of controls encodes text independently of its hidden-state flags.
    for i in range(25):
        a = b = 0
        k = 1 if i % 2 else 2
        if i in (1, 2, 9, 10):
            a = b = k
        elif i in (15, 16):
            a = k
        elif i in (17, 18):
            b = k
        elif i in (21, 22):
            a, b = 3 - k, k
        for row, (left, right, _) in enumerate(positions):
            inputs[i, row, left : left + 18] = values[row // 4, 0, a]
            inputs[i, row, right : right + 18] = values[row // 4, 1, b]
    checks = np.zeros((25, 128, 3))
    for start, flags in enumerate(
        (
            "000",
            "110",
            "001",
            "111",
            "001",
            "101",
            "011",
            "000",
            "000",
            "111",
            "000",
            "111",
        )
    ):
        checks[1 + 2 * start : 3 + 2 * start] = np.array(list(flags), dtype=float)
    logits = rng.normal(size=(25, 128, 2))
    logits[23:25] = logits[7:9]
    return {
        "inputs": inputs,
        "tokens": lengths,
        "loc": positions,
        "values": values,
        "checks": checks,
        "logits": logits,
        "ordinaryError": np.zeros(24),
        "ordinaryFirst": np.arange(24),
        "ordinaryLast": np.arange(24),
    }


class ApiMemoChecks(unittest.TestCase):
    def setUp(self):
        self.r = _fixture()

    def test_restoration_and_paired_changes(self):
        np.testing.assert_array_equal(physical(self.r), np.zeros(4))
        logits = self.r["logits"]
        logits[[7, 8, 23, 24]] = 0
        # Change both margins by the same amount. The paired vote stays tied.
        logits[23, :2, 0] = 3
        logits[23, 2, 0] = 1e-12
        logits[23, 4, 0] = -2e-12
        logits[8, 0, 1] = 1
        logits[24, 0, 0] = 1
        self.r["ordinaryError"][10] = 0.25
        self.r["ordinaryLast"][[1, 8, 10]] = 51
        np.testing.assert_array_equal(physical(self.r), [3, 2, 0.25, 3])

    def test_each_output_slot_for_all_controls(self):
        for i, source in np.ndindex(25, 2):
            row = i * 5
            start = self.r["loc"][row, source]
            token = self.r["inputs"][i, row, start + 17]
            self.r["inputs"][i, row, start + 17] = token + 1
            with (
                self.subTest(condition=i, source=source),
                self.assertRaises(ValueError),
            ):
                physical(self.r)
            self.r["inputs"][i, row, start + 17] = token

    def test_changes_outside_output_slots(self):
        for j in (0, self.r["loc"][0, 2], self.r["tokens"][0] - 1):
            bad = self.r["inputs"].copy()
            bad[8, 0, j] += 1
            with self.assertRaises(ValueError):
                physical({**self.r, "inputs": bad})
        row = np.argmin(self.r["tokens"])
        self.r["inputs"][:, row, -1] = 99
        with self.assertRaises(ValueError):
            physical(self.r)

    def test_hidden_state_channels(self):
        for condition, channel in (
            (0, 0),
            (3, 2),
            (6, 1),
            (10, 1),
            (11, 1),
            (13, 0),
            (21, 2),
            (24, 2),
        ):
            bad = self.r["checks"].copy()
            bad[condition, 54, channel] = 1 - bad[condition, 54, channel]
            with (
                self.subTest(condition=condition, channel=channel),
                self.assertRaises(ValueError),
            ):
                physical({**self.r, "checks": bad})

    def test_bad_shapes_values_and_offsets(self):
        for key, where, value in (
            ("tokens", 9, 0),
            ("loc", (9, 0), 33),
            ("loc", (9, 2), 61),
            ("checks", (7, 2, 0), -1),
            ("logits", (23, 58, 1), np.nan),
            ("ordinaryError", 1, -0.1),
            ("ordinaryFirst", 3, -1),
            ("ordinaryLast", 6, -3),
        ):
            bad = self.r[key].copy()
            bad[where] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                physical({**self.r, key: bad})
        for key, a in self.r.items():
            with self.subTest(field=key), self.assertRaises(ValueError):
                physical({**self.r, key: a[:-1]})

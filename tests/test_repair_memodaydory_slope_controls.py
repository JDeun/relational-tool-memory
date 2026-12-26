"""Synthetic label-free checks for independent slope controls."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_slope_controls import verify


def fixture():
    q = "Is the interval below 2 s?"
    text = [
        (q, "Red 1941 ms.", "Blue 1941 ms."),
        (q, "Red 1941 ms.", "Red 1943 ms."),
        (q, "Red 2001 ms.", "Red 2004 ms."),
        ("Is it red?", "Red 1900 ms.", "Blue 1900 ms."),
    ] * 8
    data = {
        k: np.zeros((11, 8, 8), np.float32)
        for k in ("orientation", "amplitude", "tail", "final")
    }
    data.update({k: np.zeros((11, 8, 8), bool) for k in ("bits", "strong", "sent")})
    data["probe"] = np.zeros((8, 8), np.float32)
    data["h42"] = np.tile(
        np.array(
            [[1, 0], [0, 1], [-1, 0], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1]],
            np.float32,
        ),
        (11, 8, 1, 1),
    )
    for k, row in (
        ("numeric", [1, 1, 1, 0]),
        ("signal", [0, 1, 1, 1]),
        ("shared", [1, 0, 0, 0]),
        ("near", [0, 1, 0, 0]),
        ("boundary", [0, 0, 1, 0]),
    ):
        data[k] = np.tile(np.array(row, bool), (8, 1))
    data["delta"] = np.zeros_like(data["h42"])
    first = np.array([-0.05, 0.05], np.float32) / np.float32(np.sqrt(2))
    data["delta"][1, :, 0] = first
    data["delta"][1, :, 1] = -first
    for k in ("raw", "gate"):
        data[k] = np.zeros((11, 8, 4), np.float32)
        data[k][1, :, 0] = -1
        data[k][[2, 9]] = 0.25
    data["orientation"][[2, 9]] = [0.25, 0, -0.25, 0, 0, 0, 0, 0]
    data["strong"][9, :, [0, 2]] = True
    data["sent"][9, :, [1, 3]] = True
    data["tail"][:] = [1, -1, 1, 2, 1, -1, 0, -0.2]
    data["tail"][1, :, 0] = 0.1
    data["tail"][9, :, :4] = 0
    data["final"][:] = data["tail"]
    data["final"][10, :, :4] = [0, 0, 1.5, 1.5]
    data["final"][10, :, 6:] += np.float32(0.4)
    data["bits"][:] = data["final"] > 0
    data["bits"][9, :, :4] = [True, False, False, True]
    r = np.array([0, 0, 0, 0, 0, 0.25], np.float32)
    theta = np.array([0.25, 0, 0], np.float32)
    return data, r, theta, text


class SlopeControls(unittest.TestCase):
    def test_rule_category_and_transfer(self):
        args = fixture()
        result = verify(*args)
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        self.assertEqual(result["strong"], 16)
        self.assertEqual(result["sent"], 16)
        self.assertEqual(result["pending"], 32)
        self.assertEqual(result["categoryOffsets"], 8)
        self.assertEqual(result["averagedPairs"], 16)
        self.assertTrue(result["removedExact"])
        self.assertEqual(result, verify(*args[:3], np.reshape(args[3], (8, 4, 3))))

    def test_abstention_and_all_early(self):
        raw, relation, theta, text = fixture()
        relation[-1] = 0.125
        raw["raw"][[2, 9]] = 0.125
        raw["gate"][[2, 9]] = 0
        raw["sent"][9] = False
        raw["tail"][9, :, 1:4:2] = [-1, 2]
        raw["final"][9] = raw["tail"][9]
        self.assertEqual(verify(raw, relation, theta, text)["pending"], 48)
        theta[:] = [0, 0, -0.25]
        raw["orientation"][[2, 9]] = -0.25
        raw["strong"][9] = True
        for key in ("tail", "final", "bits"):
            raw[key][9] = 0
        self.assertEqual(verify(raw, relation, theta, text)["pending"], 0)

    def test_corruption(self):
        for k, index, value in (
            ("h42", (9, 0, 0, 0), -1),
            ("raw", (0, 0, 1), 0.1),
            ("gate", (1, 1, 0), 0.5),
            ("gate", (9, 1, 0), 0),
            ("probe", (2, 3), 0.1),
            ("probe", (0, 1), np.inf),
            ("delta", (1, 0, 1, 0), 0.1),
            ("delta", (9, 0, 1, 0), 0.1),
            ("amplitude", (10, 0, 1), 1),
            ("near", (3, 1), False),
            ("strong", (9, 2, 0), False),
            ("sent", (9, 0, 1), False),
            ("bits", (9, 1, 1), True),
            ("bits", (0, 0, 1), True),
            ("tail", (8, 0, 1), -0.25),
            ("tail", (9, 1, 1), 1),
            ("final", (10, 1, 7), 1),
        ):
            with self.subTest(key=k, index=index), self.assertRaises(ValueError):
                args = fixture()
                args[0][k][index] = value
                verify(*args)
        raw, r, theta, records = fixture()
        for bad in (records[:-1], [records[1]] * 32, []):
            with self.assertRaises(ValueError):
                verify(raw, r, theta, bad)
        with self.assertRaises(ValueError):
            verify(raw, -r, theta, records)
        with self.assertRaises(ValueError):
            verify(raw, r, -theta, records)

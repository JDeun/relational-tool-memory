"""R8089 input and paired-control guards using only synthetic captures."""

import unittest
from unittest.mock import call, patch

import numpy as np
import rtm_repair_memotopic_policy as policy


class TrainingOnly:
    def __init__(self, north):
        self.north = north

    def __getitem__(self, rows):
        if rows != slice(None, 256):
            raise AssertionError("Attempted to read southern targets")
        return self.north


def fixture():
    row = np.arange(512)
    order = (row // 2) % 2
    service = row % 2
    ambiguous = (row // 4) % 2
    pref = (row // 8) % 2
    past = (row // 16) % 2
    cards = np.array(["first", "second"])[np.stack((order, 1 - order), 1)]
    keys = np.column_stack(
        (
            past,
            ambiguous,
            np.ones_like(row),
            pref,
            order,
            np.zeros_like(row),
            1 - order,
            np.zeros_like(row),
        )
    )
    labels = np.column_stack((pref, np.where(ambiguous, 6 + (past ^ service), 8)))
    steps = np.tile(np.repeat(np.arange(256).reshape(16, 16), 2, axis=0), (4, 1))
    d = {
        "site": np.repeat(["north", "south"], 256),
        "cards": cards,
        "query": service.astype(str),
        "keys": keys,
        "steps": steps,
        "task": np.arange(128) % 2,
        "general": np.full(120, "example"),
        "target": TrainingOnly(labels[:256]),
    }
    sim = np.zeros((512, 2, 6))
    sim[row, order ^ service, :] = 0.75
    tokens = np.zeros((512, 3, 20), int)
    positions = 3 + row % 3
    tokens[row, :, positions] = past[:, None] + 10
    lane = np.zeros((256, 8, 2))
    amount = np.zeros((256, 8, 8))
    # Keep a deliberate restoration failure to check that it survives.
    lane[1, 7, 1] = 0.75
    amount[1, 7, 6] = 2
    x = {
        "steps": steps.copy(),
        "task": d["task"].copy(),
        "keys": keys.copy(),
        "tokens": tokens,
        "sim": sim,
        "writePositions": np.arange(15, 19),
        "pastPos": positions,
        "bits": np.array([10, 11]),
        "pred": np.stack((lane.argmax(-1), 1 + amount.argmax(-1)), axis=2),
        "laneLogits": lane,
        "amountLogits": amount,
        "loss": np.ones((2, 128)),
        "grad": np.ones((2, 128)),
        "generalMax": np.zeros(120),
        "generalError": np.array(0.0),
        "restoreError": np.array(2.0),
        "trainSeconds": np.ones(2),
        "testSeconds": np.ones(8),
        "initial": np.full((2, 64), ord("d"), np.uint8),
        "extra": np.array([1.0]),
    }
    return d, x


class Validation(unittest.TestCase):
    def test_stacked_fields_and_direct_use_north_only(self):
        d, x = fixture()
        y = {**x, "sim": x["sim"][:, ::-1]}
        pins = {n: str(n) for n in (8086, 8087, 8088)}
        p = policy.p
        with (
            patch.object(policy, "PINS", pins),
            patch.object(policy.io, "load", side_effect=[d, x, y]) as load,
        ):
            meta, z = policy.report()
        self.assertEqual(meta["run"], 8089)
        self.assertEqual(meta["sources"], list(pins.values()))
        self.assertEqual(
            load.call_args_list,
            [
                call(p.DEST, "8086"),
                call(p.file(8087, "qwen"), "8087"),
                call(p.file(8088, "gemma"), "8088"),
            ],
        )
        self.assertEqual(set(z), {*policy.FIELDS, "direct"})
        for key in policy.FIELDS:
            np.testing.assert_array_equal(z[key], np.stack([x[key], y[key]]))
        self.assertEqual(z["direct"].shape, (2, 256, 9, 2))
        np.testing.assert_array_equal(z["direct"][0, :, 0], d["target"].north)
        self.assertTrue((z["direct"][0, :, 0] != z["direct"][1, :, 0]).any())
        np.testing.assert_array_equal(z["pred"][0, 1, [0, 7]], [[0, 1], [1, 7]])

    def test_card_swap_and_public_tokens(self):
        for field in ("sim", "keys", "writePositions", "pastPos", "bits"):
            d, x = fixture()
            x[field].flat[0] += -0.25 if field == "sim" else 1
            with (
                self.subTest(field=field),
                self.assertRaises((AssertionError, ValueError)),
            ):
                policy.validate(x, d)
        for j in range(3):
            d, x = fixture()
            x["tokens"][4, j, x["pastPos"][4]] = 11
            with self.assertRaises(AssertionError):
                policy.validate(x, d)
        for field in ("cards", "query", "site"):
            d, x = fixture()
            d[field].flat[-1] = "x"
            with self.assertRaises((AssertionError, ValueError)):
                policy.validate(x, d)

    def test_schedule_and_argmax(self):
        for field in ("steps", "task", "initial", "pred", "restoreError"):
            d, x = fixture()
            x[field].flat[-1] += 1
            with (
                self.subTest(field=field),
                self.assertRaises((AssertionError, ValueError)),
            ):
                policy.validate(x, d)
        for index in (1, 256):
            d, x = fixture()
            d["steps"][0, 0] = x["steps"][0, 0] = index
            with self.assertRaises(AssertionError):
                policy.validate(x, d)
        d, x = fixture()
        x["initial"][:] = ord("g")
        with self.assertRaises(ValueError):
            policy.validate(x, d)

    def test_general_and_numeric_guards(self):
        d, x = fixture()
        for field in (
            "loss",
            "grad",
            "pred",
            "tokens",
            "bits",
            "initial",
            "trainSeconds",
            "testSeconds",
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                policy.validate({**x, field: x[field][:-1]}, d)
        for field in ("extra", "loss", "sim", "amountLogits", "laneLogits"):
            damaged = x[field].copy()
            damaged.flat[0] = np.nan
            with self.subTest(field=field), self.assertRaises(ValueError):
                policy.validate({**x, field: damaged}, d)
        x["generalMax"][0] = 0.004
        with self.assertRaises(ValueError):
            policy.validate(x, d)
        x["generalError"] = np.array(0.004)
        with self.assertRaises(ValueError):
            policy.validate(x, d)

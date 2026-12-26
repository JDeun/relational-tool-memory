"""Synthetic R8062 schedules with shuffled row indices and guarded training views."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_memoquotabatch_schedule import regroup


def synthetic():
    rng = np.random.default_rng(113)
    # Under each of 16 public contexts, two distinct current/probe combinations
    # are singletons and two rows share the third combination.
    context = list(product(("openapi", "mcp"), ("amber", "slate"), (0, 1), (0, 1)))
    rows = [(*c, *obs) for c in context for obs in ((0, 1), (1, 0), (1, 1), (1, 1))]
    order = rng.permutation(64)
    d = {
        k: np.array(v)[order]
        for k, v in zip(
            ("transport", "preferred", "past", "reliability", "current", "probe"),
            zip(*rows, strict=True),
            strict=True,
        )
    }
    d["site"] = np.full(64, "north")
    d["steps"] = (
        np.stack([rng.permutation(64) for _ in range(8)])
        .reshape(64, 8)
        .astype(np.int16)
    )
    d["task"] = np.tile(np.repeat([1, 0], 8), 4)
    return d, order


class NorthOnly:
    def __init__(self, values):
        self.values = values

    def __getitem__(self, index):
        if index != slice(64):
            raise AssertionError("Access outside the training partition")
        return self.values[index]


class QuantitySchedule(unittest.TestCase):
    def test_first_occurrence_order(self):
        d, identity = synthetic()
        before = d["steps"].copy()
        after = regroup(d)
        self.assertEqual(before.shape, after.shape)
        self.assertEqual(before.dtype, after.dtype)
        self.assertFalse(np.shares_memory(before, after))
        np.testing.assert_array_equal(d["steps"], before)
        np.testing.assert_array_equal(after[d["task"] == 0], before[d["task"] == 0])
        for start in range(0, 64, 16):
            old = identity[before[start : start + 8]].ravel().tolist()
            new = identity[after[start : start + 8]]
            singles = [i for i in old if i % 4 < 2]
            pairs = [i for i in old if i % 4 >= 2 and old.index(i) < old.index(i ^ 1)]
            np.testing.assert_array_equal(new[:, 4:].ravel(), singles)
            np.testing.assert_array_equal(
                new[:, :4].reshape(16, 2), [[i, i ^ 1] for i in pairs]
            )
            np.testing.assert_array_equal(np.sort(new.ravel()), np.arange(64))
        np.testing.assert_array_equal(regroup({**d, "steps": after}), after)

    def test_public_only_and_alternating_tasks(self):
        d, _ = synthetic()
        reorder = np.arange(64).reshape(4, 2, 8)[:, ::-1].transpose(0, 2, 1).ravel()
        d["steps"], d["task"] = d["steps"][reorder], d["task"][reorder]
        expected = regroup(d)
        guarded = {
            k: v if k in ("steps", "task") else NorthOnly(v) for k, v in d.items()
        }
        np.testing.assert_array_equal(regroup(guarded), expected)
        keys = np.column_stack(
            [d[k] for k in ("past", "current", "probe", "reliability")]
            + [d["preferred"] == "slate"]
        )
        public = {
            k: guarded[k] for k in ("steps", "task", "site", "preferred", "transport")
        }
        public["keys"] = NorthOnly(2 * keys.astype(np.float32) - 1)
        np.testing.assert_array_equal(regroup(public), expected)

    def test_reject_bad_schedule_or_groups(self):
        d, _ = synthetic()
        for bad in (-1, 64, d["steps"][0, 1]):
            invalid = d["steps"].copy()
            invalid[0, 0] = bad
            with self.assertRaises(ValueError):
                regroup({**d, "steps": invalid})
        for name, values in (
            ("task", np.zeros(64, dtype=int)),
            ("steps", d["steps"].astype(float)),
            ("site", np.full(64, "south")),
            ("transport", np.full(64, "openapi")),
            ("keys", np.zeros((64, 4))),
        ):
            with self.assertRaises(ValueError):
                regroup({**d, name: values})

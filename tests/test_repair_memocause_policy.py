"""Synthetic input visibility and frozen action checks for R7617."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memocause_policy as p


def example(collision=False):
    first = [0, 1, 1, 0, 2, 3, 4, 5] if collision else list(range(8))
    last = [0, 1, 0, 1, 2, 3, 4, 5] if collision else list(range(8))
    runs = []
    for item in range(32):
        t = 2 * (item % 4)
        rows = []
        for source, values in enumerate((first, last)):
            rows.append(
                [repr((item // 4, source)), repr(values[t]), repr(values[t + 1])]
            )
        rows.append(["query", "left", "right"])
        runs.append(rows)
    x = {
        "pick": np.ones((32, 8, 8), np.int8),
        "actions": np.zeros((2, 32, 8, 8, 8, 5, 5), np.int8),
        "full": np.zeros((2, 32, 8, 8, 8, 5), np.int8),
    }
    return {"runs": np.asarray(runs)}, x


class CausePolicyTest(unittest.TestCase):
    def test_freeze_first_reader_and_pick(self):
        d, x = example(True)
        rng = np.random.default_rng(7617)
        for k, v in x.items():
            v[:] = rng.integers(0, 3, v.shape) - (k != "pick")
        z = p.policy(d, x)
        np.testing.assert_array_equal(z["votes"][..., 0], x["actions"][..., 0, :])
        np.testing.assert_array_equal(z["votes"][..., 1], x["full"])
        np.testing.assert_array_equal(z["pick"], x["pick"])
        x["pick"].fill(0)
        self.assertTrue(z["pick"].any())
        d["runs"][:, 2] = "ignored"
        x["actions"][..., 1:, :] = 0
        updated = p.policy(d, x)
        np.testing.assert_array_equal(z["votes"], updated["votes"])
        np.testing.assert_array_equal(z["actualReruns"], updated["actualReruns"])
        self.assertEqual(p.validate(z).shape, (8, 2, 8))

    def test_historical_calls_only(self):
        d, x = example()
        executed = []

        def make(i):
            def fn(family, slot):
                if slot not in (0, 1):
                    raise AssertionError("Query must not be executed")
                executed.append((family, slot, i))
                return i

            return fn

        specs = [
            (("a", "b"), (make(i), make(i + 1)), (group, 0), (group, 1), (group, 2))
            for group in range(8)
            for i in range(0, 8, 2)
        ]
        with (
            patch.object(p.src, "factories", return_value=specs),
            patch.object(p.io, "load", side_effect=[d, x]),
            patch.object(p, "PINS", {7611: "d", 7614: "x"}),
        ):
            meta, z = p.report()
        self.assertEqual(meta["sources"], ["d", "x"])
        self.assertEqual(len(executed), 128)
        self.assertEqual(len(set(executed)), 128)
        np.testing.assert_array_equal(z["actualReruns"], d["runs"][:, :2])

    def test_malformed_inputs(self):
        for key, value in (("pick", 3), ("actions", 2), ("full", -2)):
            with self.subTest(key=key):
                d, x = example()
                x[key].flat[0] = value
                with self.assertRaises(ValueError):
                    p.policy(d, x)
        d, x = example()
        d["runs"][1, :2, 1:] = d["runs"][0, :2, 1:]
        with self.assertRaises(ValueError):
            p.policy(d, x)
        d, x = example()
        d["runs"][3, 1, 0] = "wrong"
        with self.assertRaises(ValueError):
            p.policy(d, x)

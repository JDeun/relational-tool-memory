"""Synthetic R8044 archive guards. No held-out target comparisons."""

import unittest
from unittest.mock import call, patch

import numpy as np
import rtm_repair_memoquotaact_data as data
import rtm_repair_memoquotaact_direct as direct
import rtm_repair_memoquotaact_policy as policy
from test_repair_memoquotaact_direct import Guard, synthetic


def captures():
    d = synthetic()
    d["steps"], d["task"] = data.schedule()
    d["general"] = np.zeros(1)
    rng = np.random.default_rng(8044)
    lane = rng.normal(size=(64, 10, 2))
    amount = rng.normal(size=(64, 10, 8))
    lane[0, 0], amount[0, 0] = 0, 0
    lane[0, 8, 1], amount[0, 8, 7] = 100, 100
    x = {
        "pred": np.stack((lane.argmax(-1), amount.argmax(-1) + 1), axis=-1),
        "laneLogits": lane,
        "amountLogits": amount,
        "keys": data.public(d)["keys"][64:],
        "loss": rng.random((2, 64)),
        "steps": d["steps"].copy(),
        "task": d["task"].copy(),
        "generalError": np.array(0.003),
        "restoreError": np.array(12.0),
    }
    return d, x


class PolicyGuard(unittest.TestCase):
    def test_freeze_without_test_labels_or_restoration_filter(self):
        d, x = captures()
        other = {**x, "generalError": np.array(0.0)}
        expected = direct.predict(d)
        for key in ("target", "weight"):
            d[key] = Guard(d[key], d["site"] == "north")
        pins = {n: str(n) for n in (8041, 8042, 8043)}
        with (
            patch.object(policy, "PINS", pins),
            patch.object(policy.io, "load", side_effect=(d, x, other)) as load,
        ):
            meta, z = policy.report()
        self.assertEqual(
            load.call_args_list,
            [
                call(data.DEST, "8041"),
                call(data.file(8042, "qwen"), "8042"),
                call(data.file(8043, "gemma"), "8043"),
            ],
        )
        self.assertEqual(meta["sources"], list(pins.values()))
        self.assertEqual(meta["run"], 8044)
        self.assertEqual(meta["arms"], data.ARMS)
        self.assertEqual(set(z), {*policy.FIELDS, "direct"})
        for name in policy.FIELDS:
            np.testing.assert_array_equal(z[name], np.stack([x[name], other[name]]))
        np.testing.assert_array_equal(z["direct"], expected)
        np.testing.assert_array_equal(z["pred"][0, 0, [0, 8]], [[0, 1], [1, 8]])

    def test_schedules(self):
        d, x = captures()
        swapped = x["steps"].copy()
        swapped[0] = swapped[0, ::-1]
        with self.assertRaises(ValueError):
            policy.validate({**x, "steps": swapped}, d)
        # Corrupt both schedules identically to exercise independent coverage.
        for start in range(0, 64, 16):
            for i in (start, start + 1):
                for bad in (x["steps"][i, 1], 64, -1):
                    steps = x["steps"].copy()
                    steps[i, 0] = bad
                    with self.assertRaises(ValueError):
                        policy.validate({**x, "steps": steps}, {**d, "steps": steps})
        for bad in (1, 2):
            task = x["task"].copy()
            task[0] = bad
            with self.assertRaises(ValueError):
                policy.validate({**x, "task": task}, {**d, "task": task})

    def test_public_inputs_and_constrained_argmax(self):
        d, x = captures()
        for j in range(5):
            keys = x["keys"].copy()
            keys[-1, j] *= -1
            with self.assertRaises(ValueError):
                policy.validate({**x, "keys": keys}, d)
        for bad in ([1, 1], [0, 0], [0, 2], [0, 9]):
            pred = x["pred"].copy()
            pred[0, 0] = bad
            with self.assertRaises(ValueError):
                policy.validate({**x, "pred": pred}, d)

    def test_invalid_arrays_and_general_error(self):
        d, x = captures()
        for name, values in x.items():
            with self.assertRaises(ValueError):
                policy.validate({**x, name: values[None]}, d)
            bad = values.astype(float)
            bad.flat[-1] = np.inf
            with self.assertRaises(ValueError):
                policy.validate({**x, name: bad}, d)
        for name in ("task", "steps", "pred"):
            with self.assertRaises(ValueError):
                policy.validate({**x, name: x[name].astype(float)}, d)
        for name, value in (
            ("generalError", 0.0030001),
            ("generalError", -1.0),
            ("restoreError", -1.0),
        ):
            with self.assertRaises(ValueError):
                policy.validate({**x, name: np.array(value)}, d)

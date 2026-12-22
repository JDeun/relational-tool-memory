"""Synthetic placement and comparator guards for R8059, with no archived predictions."""

import unittest
from unittest.mock import call, patch

import numpy as np
import rtm_repair_memoquotanear_policy as policy
from test_repair_memoquotaact_policy import captures


def pair():
    d, old = captures()
    tokens = np.zeros((128, 3, 16), dtype=int)
    tokens[..., 3:7] = 9
    old.update(
        tokens=tokens,
        positions=np.arange(3, 7),
        laneIDs=np.array([19, 20]),
        markers=np.arange(9, 19),
        amountIDs=np.arange(11, 19),
        layer=np.array(8),
        **{
            "external_encode.3.cross.weight": np.zeros((8, 10)),
            "external_write.2.weight": np.ones((32, 8)),
            "slot_write.2.weight": np.ones((32, 8)),
        },
    )
    new = {k: v.copy() for k, v in old.items()}
    new["writePositions"] = np.arange(11, 15)
    new["external_encode.3.cross.weight"] += 0.000009
    new["external_write.2.weight"] -= 0.000018
    new["slot_write.2.weight"] *= 3
    new["loss"][1] += 0.000009
    new["loss"][0] += 1
    new["pred"][0, 0, 0] = 1
    new["laneLogits"][0, 0, 1] = 10
    return d, old, new


class NearPlacement(unittest.TestCase):
    def test_report_keeps_direct_and_controls(self):
        d, old, new = pair()
        d.pop("target")
        d.pop("weight")
        previous = {
            "direct": np.ones((64, 5, 2), dtype=int),
            "pred": np.stack([old["pred"]] * 2),
        }
        p = policy.p
        ids = (8051, 8052, 8053, 8056, 8057, 8058)
        pins = {n: str(n) for n in ids}
        with (
            patch.object(policy, "PINS", pins),
            patch.object(
                policy.io, "load", side_effect=[d, previous, old, new, old, new]
            ) as load,
            patch.object(
                policy.prior, "validate", wraps=policy.prior.validate
            ) as validate,
        ):
            meta, z = policy.report()
        self.assertEqual(validate.call_count, 2)
        self.assertEqual(
            load.call_args_list,
            [
                call(p.DEST, "8056"),
                call(p.base.file(8053, "policy"), "8053"),
                call(p.base.file(8051, "qwen"), "8051"),
                call(p.file(8057, "qwen"), "8057"),
                call(p.base.file(8052, "gemma"), "8052"),
                call(p.file(8058, "gemma"), "8058"),
            ],
        )
        self.assertEqual(meta["run"], 8059)
        self.assertEqual(meta["sources"], list(pins.values()))
        self.assertEqual(set(z), {*policy.prior.FIELDS, "direct"})
        self.assertIs(z["direct"], previous["direct"])
        for key in policy.prior.FIELDS:
            np.testing.assert_array_equal(z[key], np.stack([new[key]] * 2))

    def test_slots(self):
        _, old, new = pair()
        for slots in (
            np.arange(12, 16),
            np.arange(10, 14),
            old["positions"],
            np.array([11, 12, 12, 14]),
            np.arange(11, 15, dtype=float),
            np.arange(11, 14),
        ):
            with self.assertRaises(ValueError):
                policy.matched(old, {**new, "writePositions": slots})
        for x in (old, new):
            x["tokens"][0, 2, 5] += 1
        with self.assertRaises(AssertionError):
            policy.matched(old, new)

    def test_public_arrays_and_shapes(self):
        _, old, new = pair()
        for key in (
            "tokens",
            "positions",
            "laneIDs",
            "amountIDs",
            "markers",
            "layer",
            "steps",
            "task",
            "keys",
        ):
            changed = new[key].copy()
            changed.flat[-1] += 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                policy.matched(old, {**new, key: changed})
        for extra in (
            {"unexpected": np.zeros(1)},
            {"slot_write.2.weight": np.ones((31, 8))},
        ):
            with self.assertRaises(ValueError):
                policy.matched(old, {**new, **extra})

    def test_control_actions_parameters_and_training(self):
        _, old, new = pair()
        for arm in (1, 2, 9):
            changed = new["pred"].copy()
            changed[-1, arm, 0] ^= 1
            with self.assertRaises(AssertionError):
                policy.matched(old, {**new, "pred": changed})
        for key in (
            "external_encode.3.cross.weight",
            "external_write.2.weight",
            "loss",
        ):
            changed = new[key].copy()
            changed.flat[-1] += 0.001
            with self.assertRaises(AssertionError):
                policy.matched(old, {**new, key: changed})
            changed.flat[-1] = np.nan
            with self.assertRaises(ValueError):
                policy.matched(old, {**new, key: changed})

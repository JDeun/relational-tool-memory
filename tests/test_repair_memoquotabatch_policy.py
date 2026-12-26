"""Synthetic controls for R8065. Never read the learned model output archives."""

import unittest
from unittest.mock import call, patch

import numpy as np
import rtm_repair_memoquotabatch_policy as policy
from test_repair_memoquotanear_policy import pair


def captures():
    d, _, old = pair()
    new = {k: v.copy() for k, v in old.items()}
    # Shuffle the quantity observations across batches within a cycle.
    for start in range(1, 64, 16):
        block = new["steps"][start : start + 16 : 2]
        block[:] = np.roll(block.ravel(), 3).reshape(8, 8)
    d["steps"] = new["steps"].copy()
    new["loss"][:, 0] += 0.00009
    new["loss"][:, 1:] += 0.25
    for arm, field in ((0, "slot_write.2.weight"), (9, "external_write.2.weight")):
        new[field] *= 2
        lane = int(old["pred"][0, arm, 0]) ^ 1
        new["pred"][0, arm, 0] = lane
        new["laneLogits"][0, arm, lane] = 99
    return d, old, new


class BatchPolicy(unittest.TestCase):
    def test_new_training_and_frozen_actions(self):
        d, old, new = captures()
        d.pop("target")
        d.pop("weight")
        previous = {
            "direct": np.ones((64, 5, 2), int),
            "pred": np.stack([old["pred"]] * 2),
        }
        pins = {i: str(i) for i in (8057, 8058, 8059, 8062, 8063, 8064)}
        p = policy.p
        with (
            patch.object(policy, "PINS", pins),
            patch.object(
                policy.io, "load", side_effect=[d, previous, old, new, old, new]
            ) as load,
            patch.object(
                policy.prior, "validate", wraps=policy.prior.validate
            ) as validate,
        ):
            meta, result = policy.report()
        self.assertEqual(validate.call_count, 2)
        self.assertEqual(
            load.call_args_list,
            [
                call(p.DEST, "8062"),
                call(p.base.file(8059, "policy"), "8059"),
                call(p.base.file(8057, "qwen"), "8057"),
                call(p.file(8063, "qwen"), "8063"),
                call(p.base.file(8058, "gemma"), "8058"),
                call(p.file(8064, "gemma"), "8064"),
            ],
        )
        self.assertEqual(meta["run"], 8065)
        self.assertEqual(meta["sources"], list(pins.values()))
        self.assertEqual(set(result), {*policy.prior.FIELDS, "direct"})
        self.assertIs(result["direct"], previous["direct"])
        for key in policy.prior.FIELDS:
            np.testing.assert_array_equal(result[key], np.stack([new[key]] * 2))

    def test_schedule_guards(self):
        _, old, new = captures()
        with self.assertRaises(ValueError):
            policy.matched(old, old)
        for step in (0, 62, 1, 63):
            changed = new["steps"].copy()
            if step % 2:
                changed[step, 0] = changed[step, 1]
            else:
                changed[step] = changed[step, ::-1]
            with self.subTest(step=step), self.assertRaises(AssertionError):
                policy.matched(old, {**new, "steps": changed})

    def test_unchanged_inputs_and_layout(self):
        _, old, new = captures()
        for key in (
            "tokens",
            "positions",
            "writePositions",
            "laneIDs",
            "amountIDs",
            "markers",
            "keys",
            "layer",
            "task",
        ):
            changed = new[key].copy()
            changed.flat[0] += 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                policy.matched(old, {**new, key: changed})
        for changed in (
            {"extra": np.zeros(1)},
            {"loss": new["loss"][:, :-1]},
            {"external_write.2.weight": np.zeros((8, 32))},
        ):
            with self.assertRaises(ValueError):
                policy.matched(old, {**new, **changed})

    def test_both_initial_losses_and_controls(self):
        _, old, new = captures()
        for i in (0, 1):
            loss = new["loss"].copy()
            loss[i, 0] += 0.001
            with self.assertRaises(AssertionError):
                policy.matched(old, {**new, "loss": loss})
            pred = new["pred"].copy()
            pred[63, i + 1, 0] ^= 1
            with self.assertRaises(AssertionError):
                policy.matched(old, {**new, "pred": pred})

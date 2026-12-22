"""Synthetic R8074 controls for the paired seed and batch experiment."""

import unittest
from unittest.mock import call, patch

import numpy as np
import rtm_repair_memoquotaseed_policy as policy
from test_repair_memoquotabatch_policy import captures


def paired():
    d, random, old = captures()
    d.update(randomSteps=random["steps"], seeds=np.array(policy.p.SEEDS))
    d.pop("weight")
    d.pop("target")
    raw = {k: np.stack([np.stack([random[k], old[k]])] * 3) for k in old}
    initial = np.zeros((3, 2, 2, 64), np.uint8)
    for i in range(3):
        initial[i] = ord("a") + i
        # Seed effects on both learned paths should not trigger a control failure.
        raw["loss"][i] += i
        raw["external_write.2.weight"][i] += i
        raw["slot_write.2.weight"][i] -= i
        raw["restoreError"][i] += i
    raw.update(seeds=d["seeds"].copy(), initial=initial)
    return d, old, raw


class PairedSeeds(unittest.TestCase):
    def test_two_models_and_both_schedules(self):
        d, old, first = paired()
        second = {k: v.copy() for k, v in first.items()}
        second["amountLogits"] += 1
        second["restoreError"] += 1
        previous = {
            "pred": np.stack([old["pred"]] * 2),
            "direct": np.ones((64, 5, 2), int),
        }
        pins = {i: str(i) for i in (8063, 8064, 8065, 8071, 8072, 8073)}
        p = policy.p
        with (
            patch.object(policy, "PINS", pins),
            patch.object(
                policy.io, "load", side_effect=(d, previous, old, first, old, second)
            ) as load,
            patch.object(
                policy.batch, "matched", wraps=policy.batch.matched
            ) as matched,
            patch.object(
                policy.prior, "validate", wraps=policy.prior.validate
            ) as validate,
        ):
            meta, result = policy.report()
        self.assertEqual(matched.call_count, 6)
        self.assertEqual(validate.call_count, 12)
        self.assertEqual(
            load.call_args_list,
            [
                call(p.DEST, "8071"),
                call(policy.source.file(8065, "policy"), "8065"),
                call(policy.source.file(8063, "qwen"), "8063"),
                call(p.file(8072, "qwen"), "8072"),
                call(policy.source.file(8064, "gemma"), "8064"),
                call(p.file(8073, "gemma"), "8073"),
            ],
        )
        self.assertEqual(meta["run"], 8074)
        self.assertEqual(meta["sources"], list(pins.values()))
        self.assertEqual(set(result), {*policy.prior.FIELDS, "direct"})
        self.assertIs(result["direct"], previous["direct"])
        for k in policy.prior.FIELDS:
            self.assertEqual(result[k].shape, (3, 2, 2, *old[k].shape))
            np.testing.assert_array_equal(result[k][:, :, 0], first[k])
            np.testing.assert_array_equal(result[k][:, :, 1], second[k])

    def test_shared_hash_and_distinct_seeds(self):
        d, old, raw = paired()
        for seed, schedule, arm in np.ndindex(3, 2, 2):
            bad = raw["initial"].copy()
            bad[seed, schedule, arm, -1] = ord("0")
            with self.assertRaises(AssertionError):
                policy.validate({**raw, "initial": bad}, old, d)
        for bad in (
            raw["initial"][:2],
            raw["initial"].astype(int),
            np.full_like(raw["initial"], ord("5")),
            np.full_like(raw["initial"], ord("z")),
        ):
            with self.assertRaises(ValueError):
                policy.validate({**raw, "initial": bad}, old, d)
        for source in (raw, d):
            with (
                self.assertRaises(AssertionError),
                patch.dict(source, seeds=source["seeds"][::-1]),
            ):
                policy.validate(raw, old, d)

    def test_pair_and_archive_controls(self):
        d, old, raw = paired()
        for k in ("tokens", "positions", "writePositions", "layer", "keys", "steps"):
            both = raw[k].copy()
            both[2].reshape(2, -1)[:, 0] += 1
            with self.subTest(key=k), self.assertRaises((ValueError, AssertionError)):
                policy.validate({**raw, k: both}, old, d)
        for arm in (1, 2):
            pred = raw["pred"].copy()
            pred[1, :, 0, arm, 0] ^= 1
            logits = raw["laneLogits"].copy()
            logits[1, :, 0, arm] = logits[1, :, 0, arm, ::-1]
            with self.assertRaises(AssertionError):
                policy.validate({**raw, "pred": pred, "laneLogits": logits}, old, d)
        for arm in range(2):
            loss = raw["loss"].copy()
            loss[2, 0, arm, 0] += 1
            with self.assertRaises(AssertionError):
                policy.validate({**raw, "loss": loss}, old, d)

    def test_layout_and_registered_schedules(self):
        d, old, raw = paired()
        for altered in (
            {"other": np.array(1)},
            {"steps": raw["steps"][:, 0]},
            {"loss": raw["loss"].astype(np.float32)},
        ):
            with self.assertRaises(ValueError):
                policy.validate({**raw, **altered}, old, d)
        for field in ("randomSteps", "steps"):
            steps = d[field].copy()
            steps[1] = steps[1, ::-1]
            with self.assertRaises(ValueError):
                policy.validate(raw, old, {**d, field: steps})
        with self.assertRaises(ValueError):
            policy.validate({**raw, "steps": raw["steps"][:, ::-1]}, old, d)

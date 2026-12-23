"""Synthetic sessions for the independent repeated-delivery audit."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayreuse_audit as audit
from test_repair_memodaycontext_recount import _fixture


class TestReuseAudit(unittest.TestCase):
    def setUp(self):
        _, ledger, _, _ = _fixture()
        self.extra = {k: v for k, v in ledger.items() if k.startswith("test_")}
        versions = self.extra["versions"] = np.stack(
            [ledger[k] for k in ("test", "wrong", "restored")]
        )
        texts = np.array([f"notice{i}" for i in range(256)])
        names = np.array([["Town", "City"]] * 256)
        self.enterContext(patch.object(audit, "_notices", return_value=(texts, names)))
        ids = np.random.default_rng(855301).permutation(256)
        rng = np.random.default_rng(855303)
        orders = np.stack([rng.permutation(32)[:5] for _ in range(256)])
        schedule = []
        for _ in range(64):
            block = rng.permutation(4)
            schedule.extend(np.roll(block, j) for j in rng.permutation(4))
        self.public = {
            "prompts": texts[ids],
            "places": names[ids],
            "orders": orders,
            "schedule": np.array(schedule),
        }
        # The direct reader always trusts history. The internal reader
        # follows policy for destination zero and reverses it for one.
        grids = np.empty((256, 4, 3, 32), dtype=np.int64)
        tables = np.indices((8, 8), dtype=np.uint8)[ids // 2 % 2]
        grids[:, 0] = grids[:, 1] = versions[..., 0]
        grids[:, 2] = grids[:, 3] = versions[..., ids // 2 % 2].transpose(2, 0, 1)
        self.target = np.tile(versions[0].T[[0, 1, 1, 0]], (64, 1))[ids]
        self.raw = {
            "grid": grids,
            "pred": np.take_along_axis(grids, orders[:, None, None, :], axis=3).reshape(
                256, 4, 15
            ),
            "off": np.zeros(256, dtype=np.int64),
            "tables": tables,
            "choices": np.zeros(256, dtype=np.uint8),
            "calls": np.full(3, 10400),
            "sizes": np.tile([2048, 1, 16384, 64], (256, 1)),
        }

    def test_same_accuracy_different_pairing(self):
        stats = audit.audit(self.raw, self.public, self.extra)
        np.testing.assert_array_equal(stats["target"], self.target, strict=True)
        expected = np.array(
            [[0.5, 0.5, 0.5, 0.5, (self.target == 0).mean()], [0, 0, 0.5, 0.5, 0]]
        )
        np.testing.assert_array_equal(stats["accuracy"], expected, strict=True)
        np.testing.assert_array_equal(stats["changed"], [0, 0, 4096, 4096])
        for k in ("gridMismatch", "timedMismatch", "sampleMismatch", "restoreError"):
            np.testing.assert_array_equal(stats[k], 0)

    def test_online_deviations_are_counted(self):
        self.raw["grid"][0, 0, 2, self.public["orders"][0, 4]] ^= 1
        self.raw["pred"][2, 2, [0, 6, 12]] ^= 1
        stats = audit.audit(self.raw, self.public, self.extra)
        np.testing.assert_array_equal(stats["gridMismatch"], [1, 0])
        np.testing.assert_array_equal(stats["timedMismatch"], [0, 3])
        np.testing.assert_array_equal(stats["sampleMismatch"], [1, 0, 3, 0])
        np.testing.assert_array_equal(stats["restoreError"], [1, 0, 0, 0])

    def test_reject_invalid_lookup_and_bookkeeping(self):
        for key, index in (
            ("choices", 0),
            ("grid", (4, 1, 0, 0)),
            ("grid", (5, 3, 1, 20)),
            ("pred", (2, 1, 10)),
            ("pred", (15, 3, 4)),
            ("calls", 1),
            ("sizes", (20, 3)),
        ):
            with (
                self.subTest(key=key, index=index),
                self.assertRaises((AssertionError, ValueError)),
            ):
                bad = self.raw[key].copy()
                bad[index] ^= 1
                audit.audit({**self.raw, key: bad}, self.public, self.extra)
        bad = self.raw["off"].astype(float)
        with self.assertRaises(ValueError):
            audit.audit({**self.raw, "off": bad}, self.public, self.extra)

    def test_reject_misaligned_or_unrepaired_inputs(self):
        for k in ("prompts", "schedule", "orders"):
            with self.subTest(k=k), self.assertRaises(AssertionError):
                audit.audit(
                    self.raw, {**self.public, k: self.public[k][::-1]}, self.extra
                )
        for k, index in (
            ("versions", (2, 0, 0)),
            ("test_archive", (1, 0)),
            ("test_changed", (12, 1)),
        ):
            bad = self.extra[k].copy()
            bad[index] ^= 1
            with self.subTest(k=k), self.assertRaises(AssertionError):
                audit.audit(self.raw, self.public, {**self.extra, k: bad})

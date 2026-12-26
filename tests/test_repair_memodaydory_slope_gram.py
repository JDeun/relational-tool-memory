"""Test the full archival path with invented labels and random small states."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_slope_audit as audit
import rtm_repair_memodaydory_slope_correction as run
from rtm_repair_memodaydory_slope_changes import plan
from rtm_repair_memodaydory_slope_gram import Gram
from rtm_repair_memodaydory_slope_refit import Refit


def source(width=11):
    rng = np.random.default_rng(548419)
    layout = rng.permutation(32).reshape(8, 4).astype(np.int64)
    yes = rng.integers(0, 2, (8, 2, 2)).astype(bool)[layout // 4, (layout // 2) % 2]
    codes, groups, bits, states = plan(layout, yes)
    h, g = rng.normal(size=(2, 64, width)).astype(np.float32)
    h[0] = 0
    m = rng.normal(size=64).astype(np.float32)
    a = rng.normal(size=64)
    a[::7] = 0
    return (h, g, m, a, groups, bits), yes.reshape(64), codes, states


class TestGram(unittest.TestCase):
    def test_private(self):
        inputs, _, codes, states = source()
        bank = Gram(*inputs)
        base = Refit(*inputs)
        n = int((inputs[3] != 0).sum())
        self.assertEqual(bank.nbytes, (8 * 11 + 48) * n + 8 * n * n)
        for k in bank.__slots__:
            self.assertFalse(getattr(bank, k).flags.writeable)
            self.assertTrue(getattr(bank, k).flags.owndata)
        for x in inputs:
            x.fill(0)
        for s in [*states.reshape(-1, 8), codes]:
            a = base.apply(s)
            b = bank.apply(s)
            np.testing.assert_array_equal(run.digest(a), run.digest(b))

    def test_masks_and_degeneracy(self):
        inputs, _, codes, _ = source()
        bank = Gram(*inputs)
        for x in (
            codes[:4],
            codes.astype(float),
            np.full(8, 16, np.uint8),
            np.full(8, 17, np.uint8),
        ):
            with self.assertRaises(ValueError):
                bank.apply(x)
        inputs[1].fill(0)
        with self.assertRaises(ValueError):
            Gram(*inputs).apply(codes)
        inputs[3].fill(0)
        with self.assertRaises(ValueError):
            Gram(*inputs)

    def test_exclusion(self):
        inputs, _, codes, _ = source()
        folds = run.withheld(codes)
        self.assertEqual(folds.shape, (8, 113, 8))
        for i, block in enumerate(folds):
            self.assertTrue((block[:, i] == 16).all())
            self.assertEqual(len(np.unique(block, axis=0)), 113)
            self.assertTrue(((block[1:] != block[0]).sum(1) == 1).all())
        snapshot = folds[2, 4]
        base = run.digest(Gram(*inputs).apply(snapshot))
        for x in inputs[:4]:
            x[inputs[4] == 2] = 123
        np.testing.assert_array_equal(run.digest(Gram(*inputs).apply(snapshot)), base)

    def test_synthetic_archive(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name) / "generated"
            inputs, _, codes, _ = source()
            np.savez(Path(name) / "params.npz", **Refit(*inputs).apply(codes))
            self.enterContext(patch.object(run, "SOURCE", Path(name)))
            self.enterContext(patch.object(run, "source", source))
            self.enterContext(patch.dict(os.environ, dict.fromkeys(run.THREADS, "1")))
            with contextlib.redirect_stdout(io.StringIO()):
                run.collect(folder)
            seal = run.io.sha(folder / "correction.json")
            result = audit.audit(folder, seal)
            json.dumps(result, allow_nan=False)
            self.assertTrue(result["identical"])
            self.assertEqual(result["matchCounts"], [3267] * 3)
            self.assertEqual(result["restoredCounts"], [51] * 3)
            self.assertFalse(result["cost"]["smaller"])
            self.assertFalse(result["joint"])
            with self.assertRaises(ValueError):
                audit.audit(folder, "unsealed")
            with self.assertRaises(FileExistsError):
                run.collect(folder)

    def test_strict_ties(self):
        d = np.zeros((8, 113, 5))
        d[..., 0] = -2
        d[..., 3] = 2
        d[..., 1:3] = -1
        _, _, codes, _ = source()
        raw = {
            "states": np.vstack(
                [np.zeros((185, 8), np.uint8), run.withheld(codes).reshape(-1, 8)]
            ),
            "derivatives": d,
            "active": np.full(8, 8),
            "errors": np.zeros((8, 113, 2, 6)),
        }
        self.assertTrue(audit.influence(raw)["beatsDirect"])
        d[1:, 0, 1] = -2
        self.assertFalse(audit.influence(raw)["beatsDirect"])
        d[4, 1, 0] = d[4, 1, 3] = 0
        result = audit.influence(raw)
        self.assertTrue(result["allDescending"])
        self.assertFalse(result["stable"])
        self.assertEqual(result["nonDescendingByFold"][4][0], 1)
        costs = audit.time_cost(
            {
                "ns": np.ones((2, 12, 3, 8, 4), np.int64),
                "init": np.ones((2, 12, 3), np.int64),
                "bytes": np.ones(3, np.int64),
            }
        )
        self.assertFalse(costs["faster"])
        self.assertFalse(costs["smaller"])

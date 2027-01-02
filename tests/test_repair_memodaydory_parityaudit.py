"""Synthetic attribution checks. No checkpoint, registered answers or measured scores."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import rtm_repair_memodaydory_parityaudit as pa


class ParityAudit(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory()))
        self.s = np.zeros((20, 8, 4, 2), np.float32)
        # Alternating common and contrast odd effects. Both correct for the positive flip.
        self.c = np.tile([True, False, True, False], (8, 1))
        self.y = np.stack([np.ones_like(self.c), ~self.c], axis=-1)
        self.s[8] = np.where(self.y, 1, -1)
        self.s[11] = -self.s[8]

    def test_attribution(self):
        result = pa.paired(self.s, self.y, self.c)
        self.assertEqual(result["all"]["fixedFrom16"], 48)
        self.assertEqual(result["all"]["lostFrom16"], 0)
        self.assertEqual(result["all"]["netNumerators"], [32 * 24, 16 * 24, 0, 0])
        self.assertEqual(result["conflict"]["hits8"], 32)
        self.assertEqual(result["conflict"]["hits16"], 16)
        self.assertEqual(result["invariant"]["hits16"], 0)
        self.assertEqual(
            result, pa.paired(self.s[..., ::-1], self.y[..., ::-1], self.c)
        )
        flipped = pa.paired(self.s, ~self.y, self.c)
        self.assertEqual(flipped["all"]["lostFrom16"], 48)
        self.assertEqual(flipped["all"]["netNumerators"], [-32 * 24, -16 * 24, 0, 0])

    def test_invalid_inputs_and_replay(self):
        for s, y, c in (
            (self.s[:-1], self.y, self.c),
            (self.s, self.y, ~self.c),
            (self.s, self.y.astype(int), self.c),
            (self.s.astype(float), self.y, self.c),
        ):
            with self.assertRaises(ValueError):
                pa.paired(s, y, c)
        with (
            patch.object(pa, "audit", return_value={}),
            self.assertRaises(ArithmeticError),
        ):
            pa.paired(self.s, self.y, self.c)

    def test_synthetic_mask_integrity(self):
        with (
            patch.object(pa, "_grid", return_value=iter([((0, 0),) * 4] * 6561)),
            patch.object(pa.io, "save") as save,
        ):
            pa.capture(self.path)
        target, meta, a = save.call_args.args
        self.assertEqual(target, self.path / "subsets.json")
        self.assertFalse(a["predictions"].any())
        self.assertEqual(a["predictions"].shape, (6561, 16, 2))
        self.assertEqual(meta["pairs"], 6561)
        target.write_text(json.dumps(meta))
        with patch.object(pa.io, "load", return_value=a):
            a["predictions"][0, 0, 1] = True
            with self.assertRaisesRegex(ValueError, "decision mismatch"):
                pa.grid(self.path, "dummy")

    def test_require_verified_primary_before_interpretation(self):
        root = self.path
        scores = {"hits": [0] * 20, "byType": [[0, 0] for _ in range(20)]}
        scores["hits"][8] = 64
        scores["hits"][16] = 16
        scores["byType"][8] = [32, 32]
        scores["byType"][16] = [16, 0]
        detail = {"seal": "mock", "record": [7, 8]}
        checked = {"seal": "mock", "reproduced": True, **scores}
        for name, item in (("scores", scores), ("check", checked), ("detail", detail)):
            (root / (name + ".json")).write_text(json.dumps(item))
        replay = Mock(return_value={"seal": "mock", "record": (7, 8)})
        mocked = {
            "rtm_repair_memodaydory_agree_score": SimpleNamespace(report=replay),
            "rtm_repair_memodaydory_agree_prepare": SimpleNamespace(TEST="mock"),
            "rtm_repair_memodaydory_mistake_prepare": SimpleNamespace(
                targets=lambda _: (self.y, self.c, None)
            ),
        }
        with (
            patch.dict(sys.modules, mocked),
            patch.object(pa.io, "load", return_value={"scores": self.s}) as load,
        ):
            with self.assertRaises(ValueError):
                pa.physical(root, "wrong")
            replay.assert_not_called()
            result = pa.physical(root, "mock")
            self.assertTrue(result["verified"])
            self.assertEqual(result["observed"]["all"]["hits8"], 64)
            replay.return_value = {}
            with self.assertRaises(ValueError):
                pa.physical(root, "mock")
            load.assert_called_once()
            (root / "detail.json").unlink()
            with self.assertRaises(FileNotFoundError):
                pa.physical(root, "mock")

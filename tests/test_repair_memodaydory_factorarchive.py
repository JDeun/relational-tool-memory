"""Synthetic secondary archive, cost and scoring order."""

import json
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import rtm_repair_memodaydory_factor as factor


class FactorArchive(unittest.TestCase):
    def test_blind_roundtrip(self):
        self.enterContext(redirect_stdout(StringIO()))
        root = Path(self.enterContext(TemporaryDirectory()))
        panel, folder = root / "primary", root / "secondary"
        panel.mkdir()
        folder.mkdir()
        source, dest = panel / "route.json", folder / "factor.json"
        layout = np.arange(32).reshape(8, 4)
        conflict = layout % 4 < 2
        yes = np.stack([conflict, np.zeros_like(conflict)], -1)
        targets = Mock(return_value=(yes, conflict, layout % 2 == 0))
        meta = {"registration": "synthetic"}
        ns = np.arange(1, 15, dtype=np.int64)[:, None] * np.full(
            (14, 8), 10**9, np.int64
        )
        raw = {
            "scores": np.random.default_rng(43)
            .normal(size=(14, 8, 4, 2))
            .astype(np.float32),
            "ns": ns,
            "peak": (ns // 10**9 + 10) * 2**20,
            "baseline": np.full_like(ns, 10 * 2**20),
        }
        factor.io.save(source, meta, raw)
        args = panel, factor.io.sha(source), folder
        detail = {"seal": args[1]}
        self.enterContext(
            patch.dict(
                sys.modules,
                {
                    "rtm_repair_memodaydory_route_run": SimpleNamespace(
                        expected=lambda: meta
                    ),
                    "rtm_repair_memodaydory_route_prepare": SimpleNamespace(TEST=None),
                    "rtm_repair_memodaydory_route_score": SimpleNamespace(
                        report=Mock(return_value=detail)
                    ),
                    "rtm_repair_memodaydory_mistake_prepare": SimpleNamespace(
                        targets=targets, design=lambda _: (None, layout)
                    ),
                },
            )
        )
        with self.assertRaises(ValueError):
            factor.run("freeze", panel, "foreign", folder)
        factor.run("freeze", *args)
        digest = factor.io.sha(dest)
        with self.assertRaises(FileExistsError):
            factor.run("freeze", *args)
        with self.assertRaises((FileNotFoundError, ValueError)):
            factor.run("verify", *args, digest)
        targets.assert_not_called()
        for name in ("detail", "check"):
            (panel / (name + ".json")).write_text(json.dumps(detail))
        with self.assertRaises(ValueError):
            factor.run("freeze", *args)
        result = factor.run("verify", *args, digest)
        self.assertTrue(result["verified"])
        cost = result["sequential"]
        self.assertEqual(cost["sumSeconds"][:3], [168, 168, 8])
        self.assertEqual(cost["peakMiB"][:3], [22, 22, 11])
        self.assertEqual(cost["extraMiB"][:3], [12, 12, 1])
        with dest.with_suffix(".npz").open("ab") as fp:
            fp.write(b"tampered")
        with self.assertRaises(ValueError):
            factor.run("verify", *args, digest)
        targets.assert_called_once()
        with self.assertRaises(ValueError):
            factor.resources({**raw, "peak": raw["baseline"] - 1})

"""Synthetic seal order and fixed-column pooling, without task labels."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import rtm_repair_memodaydory_fixedcompare as fc
from test_repair_memodaydory_fixedcompare import sample


class FixedArchive(unittest.TestCase):
    def test_authorized_panels_only(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        fr = root / "rtm-dory2-factor-3f192bbaf"
        fr.mkdir()
        saved = {"route": "primary", "seal": "contrasts", "verified": True}
        (fr / "check.json").write_text(json.dumps(saved))
        replay = Mock(return_value=saved)
        self.enterContext(
            patch.dict(
                sys.modules,
                {
                    "rtm_repair_memodaydory_factor": SimpleNamespace(run=replay),
                    "rtm_repair_memodaydory_route_run": SimpleNamespace(
                        WEIGHTS="weights", FROZEN="frozen"
                    ),
                },
            )
        )
        self.enterContext(patch.object(fc.io, "sha", side_effect=lambda p: p.stem))
        fixture = {}
        for stem, n in zip(
            ("mistake", "boundwrite", "pulse", "route"), (14, 17, 12, 14), strict=True
        ):
            names = [None] * n
            for group, paths in fc.GROUPS.items():
                for i, index in enumerate(paths.get(stem, ())):
                    names[index] = group + str(i) if i else "base"
            a, *masks = sample()
            raw = {k: np.take(v, np.arange(n) % 4, axis=0) for k, v in a.items()}
            fixture[stem] = (raw, names, fc.panel(raw, *masks), masks)
        read = self.enterContext(
            patch.object(fc, "read", side_effect=lambda _, s, d: fixture[s])
        )
        with self.assertRaises(ValueError):
            fc.report(root, "primary", "foreign")
        replay.assert_not_called()
        read.assert_not_called()
        groups = fc.report(root, "primary", "contrasts")["groups"]
        self.assertEqual(groups["ridge"]["hits"][0], 96)
        for name, n in zip(("ridge", "bounded", "retained"), (24, 16, 16), strict=True):
            self.assertEqual(groups[name]["comparisons"][0]["denominator"], 2**n)
        raw, names, card, _ = fixture["route"]
        with patch.dict(card, {"hits": [1] * 14}), self.assertRaises(ValueError):
            fc.report(root, "primary", "contrasts")
        names[13] = "different"
        with self.assertRaises(ValueError):
            fc.report(root, "primary", "contrasts")

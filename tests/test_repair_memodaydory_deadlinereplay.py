"""Synthetic inputs only. Check all deadline slices and the post-seal barrier."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_deadline as d
import rtm_repair_memodaydory_formula_score as score


class DeadlineReplay(unittest.TestCase):
    def test_two_archives_and_all_paired_omissions(self):
        rng = np.random.default_rng(178)
        synthetic = (rng.integers(0, 2, size=(28, 8, 4, 2)) * 2 - 1).astype(np.float32)
        labels = np.zeros((8, 4, 2), dtype=bool)
        hits = (synthetic < 0).sum((2, 3))
        ns = rng.integers(10**9, 2**62, size=(28, 8))
        peak = rng.integers(2**48, 2**50, size=ns.shape)
        with TemporaryDirectory() as t:
            folder = Path(t)
            d.io.save(
                folder / "formula.json",
                {"dummy": True},
                {"scores": synthetic, "peak": peak, "baseline": peak // 2, "ns": ns},
            )
            digest = d.io.sha(folder / "formula.json")
            final = {"seal": digest, "dummy": True}
            card = {"seal": digest, "reproduced": True, "hits": hits.sum(1).tolist()}
            checked = folder / "check.json"
            detail = folder / "detail.json"
            checked.write_text(json.dumps({**card, "reproduced": False}))
            detail.write_text(json.dumps(final))
            seal = "0f953acf21cdbba8344130ec681f1e7ae7898a6aafcccb72436f7b0019bb9b2f"
            modules = {
                "rtm_repair_memodaydory_formula_prepare": SimpleNamespace(TEST=0),
                "rtm_repair_memodaydory_mistake_prepare": SimpleNamespace(
                    targets=lambda _: (labels,)
                ),
            }
            with (
                patch.dict(sys.modules, modules),
                patch.object(score, "report", return_value=final) as replay,
            ):
                with self.assertRaisesRegex(ValueError, "primary"):
                    d.physical(folder, digest, seal)
                replay.assert_not_called()
                checked.write_text(json.dumps(card))
                with self.assertRaises(ValueError):
                    d.physical(folder, digest, "wrong")
                replay.assert_not_called()
                detail.write_text(json.dumps({"seal": digest}))
                with self.assertRaisesRegex(ValueError, "Detail"):
                    d.physical(folder, digest, seal)
                detail.write_text(json.dumps(final))
                report = d.physical(folder, digest, seal)
                self.assertTrue(report["verified"])
                self.assertEqual(report["hitsByBatch"], hits.tolist())
                self.assertEqual(
                    [x["omitted"] for x in report["slices"]], [None, *range(8)]
                )
                for row in report["slices"]:
                    self.assertEqual([ref[0] for ref in row["references"]], [0, 8])
                    self.assertEqual(len(row["direct"]["open"]["single"]), 15)
                json.dumps(report, allow_nan=False)
                card["hits"][18] += 1
                checked.write_text(json.dumps(card))
                with self.assertRaisesRegex(ArithmeticError, "totals"):
                    d.physical(folder, digest, seal)

    def test_rank_and_event_procedures_on_many_small_ties(self):
        rng = np.random.default_rng(9704)
        for _ in range(40):
            size = (6, 5)
            hits = rng.integers(0, 9, size=size)
            ns = rng.choice([1, 19, 20, 21, 22, 23, 10**15, 2**62], size=size)
            peak = rng.integers(1, 50, size=size)
            extra = rng.integers(peak + 1)
            d._verified(hits, ns, peak, extra, 3, (0, 5, 2, 1, 4))

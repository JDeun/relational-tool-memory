"""Exercise all score strata on a generated, independent setting table."""

import json
import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_grid_call as calls
    import rtm_repair_memodaydory_grid_pass as job
    import rtm_repair_memodaydory_grid_study as study
    import rtm_repair_memodaydory_grid_train as train


@unittest.skipIf(torch is None, "requires torch")
class Scoring(unittest.TestCase):
    @staticmethod
    def fake(t, x, k):
        return {"t": t, "k": k, "x": x, "y": bool((t ^ x ^ k) % 2), "raw": "synthetic"}

    def test_synthetic_full_screen(self):
        specs = [
            {
                "name": "toy",
                "question": ["q", "p"],
                "settings": ["a", "b"],
                "inputs": list(range(8)),
            }
        ] * 8
        rows = {}
        for stage in ("first", "second", "third"):
            if stage != "first":
                rows["plan1" if stage == "second" else "plan2"] = calls.plan(rows)
            rows[stage] = [self.fake(*key) for key in calls.keys(stage, rows, None)]
        with patch.object(calls, "SPECS", specs):
            p = train.assemble(rows)
        for j, key in enumerate(("pilot", "targets")):
            rows[key] = [
                self.fake(t, x, int(p["pick"][t, i]) ^ j)
                for t, spec in enumerate(calls.draw())
                for i, x in enumerate(spec["held"])
            ]
        truth, first, other = study.table(rows, p)
        self.assertTrue((first != other).all())
        bits = np.broadcast_to(~truth[:, None], (8, len(job.ARMS), 8)).copy()
        bits[:, 0] = truth
        d = job.decisions(p, {"bits": bits}, "test")
        out = study.evaluate(d, p, rows)
        self.assertTrue(out["metrics"]["passes"])
        self.assertEqual(out["metrics"]["fullGap"], 64)
        self.assertEqual(out["metrics"]["omissionGaps"], [56] * 8)
        self.assertEqual(out["recheck"]["hits"]["opposite"], 16)
        self.assertEqual(out["strata"]["effect"]["n"], 64)
        self.assertEqual(out["metrics"]["arms"]["positive"]["both"], 32)
        json.dumps(out, allow_nan=False)
        bits[:, job.ARMS.index("output")] = truth
        d = job.decisions(p, {"bits": bits}, "test")
        self.assertFalse(study.evaluate(d, p, rows)["metrics"]["passes"])

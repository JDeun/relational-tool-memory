"""Independent fake stages and an unregistered synthetic front-end pass."""

import json
import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_crest_run as run


@unittest.skipIf(torch is None, "requires torch")
class CrestTests(unittest.TestCase):
    def test_synthetic_pass(self):
        c, w, ids, loc, _ = run.fixture(torch.float32, 811232)
        with patch.object(run.core, "YN", (1, 2)):
            row = run.sample(run.Probe(c, w, chunk=2), ids, loc)
        self.assertEqual(row["reference"].tobytes(), row["result"].tobytes())
        self.assertEqual(row["plain"], row["located"])
        events = json.loads(row["events"])
        self.assertEqual([r["stage"] for r in events], list(range(-1, 53)))
        self.assertEqual(max(r["peak"] for r in events), row["located"])

    def _archive(self):
        data = {}
        for kind in run.TOL:
            data[kind + "_reference"] = np.zeros((8, 2, 8), dtype=kind)
            data[kind + "_result"] = np.zeros((8, 2, 8), dtype=kind)
            data[kind + "_width"] = np.array(
                [[16 + 4 * (s % 4)] * 2 for s in run.SEEDS]
            )
            for k in ("plain", "located"):
                data[kind + "_" + k] = np.tile([100, 90], (8, 1))
            data[kind + "_events"] = np.tile(
                [
                    json.dumps(
                        [
                            {
                                "stage": s,
                                "peak": p if s in (0, 5) else 1,
                                "op": "build",
                                "shape": [4],
                                "bytes": 16,
                            }
                            for s in range(-1, 53)
                        ]
                    )
                    for p in (100, 90)
                ],
                (8, 1),
            )
        return data

    def test_reject_trace_and_numerical_mismatch(self):
        data = self._archive()
        ok = run.describe(data)
        self.assertTrue(ok["allFirstAtZero"] and ok["allSmaller"])
        self.assertEqual(
            ok["records"]["float64"][2]["chunks"]["2"]["tiedStages"], [0, 5]
        )
        for key in ("plain", "reference", "result"):
            changed = self._archive()
            changed["float32_" + key][1, 1] += 1
            self.assertFalse(run.describe(changed)["verified"])
        data["float64_width"][2, 1] += 1
        with self.assertRaises(ValueError):
            run.describe(data)

    def test_chunk_tie_does_not_count_as_saving(self):
        data = self._archive()
        for key in ("plain", "located", "events"):
            data["float64_" + key][0, 1] = data["float64_" + key][0, 0]
        result = run.describe(data)
        self.assertFalse(result["allSmaller"])
        self.assertTrue(result["allFirstAtZero"])


if __name__ == "__main__":
    unittest.main()

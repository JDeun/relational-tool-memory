import unittest
from pathlib import Path

import rtm_repair_memodaydory_eider_worker as w
from rtm_repair_memodaydory_eider_grade import FLAG_COUNT


class Workflow(unittest.TestCase):
    def test_seals(self):
        preceding = set()
        for key, (inputs, outputs) in w.PHASES.items():
            self.assertTrue(set(inputs) <= preceding)
            self.assertFalse(preceding.intersection(outputs))
            if key == "fit":
                self.assertEqual(
                    set(inputs), {"capture.npz", "training.json", "history.json"}
                )
                self.assertTrue("predictions.json" in outputs)
            if key in {"targets", "probes"}:
                self.assertIn("predictions.json", preceding)
            preceding.update(outputs)
        self.assertEqual(
            FLAG_COUNT + len(w.STATE_FLAGS | w.READ_FLAGS | w.OBSERVED_FLAGS), 1674
        )

    def test_path(self):
        self.assertEqual(w.REGISTER, "51b375a8bb96ed3b0c353c258acefab430bdc34a")
        with self.assertRaises(ValueError):
            w.run("seed", Path("missing"), Path("other"))

    def test_one_channel(self):
        signal = [[[0, 1, 0, 0], [1, 0, 0, 1]]]
        table = {
            "action": [[[1, 2], [0, 3]]],
            "bits": [[[[0, 1], [1, 0]], [[1, 1], [1, 0]]]],
            "route": [[[[1, 2], [1, 1]], [[0, 0], [2, 2]]]],
        }
        expected = [[[1, 2, 1], [0, 2, 3]]]
        self.assertEqual(w.selected(table, signal), expected)
        self.assertEqual(w.selected(table, [[[0, 1, 1, 1], [1, 1, 1, 1]]]), expected)

    def test_cloned_work(self):
        probes = {"signal": [[[0, 1, 0, 0], [1, 0, 0, 1]]]}
        p = {
            "action": [[[1, 2], [0, 3]]] * 4,
            "bits": [[[[0, 1], [1, 0]], [[1, 1], [1, 0]]]] * 4,
            "route": [[[[0, 0], [0, 0]], [[0, 0], [0, 0]]] for _ in range(4)],
        }
        p["route"][3][1][1][1] = 2
        pred = {k: p for k in ("internal", "direct", "removed", "full", "fullRemoved")}
        raw = {
            name + "_" + k: v
            for name in (
                "editNew",
                "editUndo",
                "editAgain",
                "revised_removed",
                "revised_full",
                "revised_fullRemoved",
            )
            for k, v in p.items()
        }
        raw["lengths"] = [1, 2, 3, 4]
        raw["nonzero"] = [[True, False] for _ in range(4)]
        raw["chosen_internal"] = [
            [[[0, x], [0, 0]], [[0, 0], [0, y]]]
            for x, y in ((0, 6), (8, 9), (10, 0), (0, 11))
        ]
        raw["chosen_direct"] = [[[[0, 8], [0, 0]], [[0, 0], [0, 8]]]] * 4
        work = w.observed_work(pred, probes, raw)
        self.assertEqual(work["internal"]["byLayer"], [12, 11, 11, 2, 2])
        self.assertEqual(work["internal"]["rows"], 38)
        self.assertEqual(work["direct"]["byLayer"], [20, 20, 20, 0, 0])
        self.assertEqual(work["internal"]["counts"]["end"], 3)
        out = w.revision(pred, probes, raw, [0] * 4)
        self.assertEqual(set(out), w.OBSERVED_FLAGS)
        self.assertTrue(all(type(v) is bool for v in out.values()))
        self.assertTrue(out["rowsFewer"] and out["used_internal_native"])
        self.assertFalse(out["observedNonzero"] or out["used_direct_native"])
        raw["nonzero"][3][1] = True
        self.assertTrue(w.revision(pred, probes, raw, [0] * 4)["observedNonzero"])
        p["route"][0][0][0][1] = 1
        raw["editNew_bits"] = [[[[0, 0], [0, 0]], [[0, 0], [0, 0]]]] * 3 + [
            [[[1, 1], [0, 0]], [[0, 0], [0, 0]]]
        ]
        self.assertTrue(
            w.revision(pred, probes, raw, [0] * 4)["writeOnlyMove_internal"]
        )
        with self.assertRaises(ValueError):
            w.revision(pred, probes, raw, [0, 1, 0, 1])

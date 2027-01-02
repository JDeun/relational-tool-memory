import unittest
from pathlib import Path

import rtm_repair_memodaydory_dunnock_worker as w
from rtm_repair_memodaydory_dunnock_grade import FLAG_COUNT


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
            FLAG_COUNT + len(w.STATE_FLAGS | w.READ_FLAGS | w.OBSERVED_FLAGS), 4458
        )

    def test_path(self):
        self.assertEqual(w.REGISTER, "812f594991473470aeda722958214b79c9f06ed4")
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

    def test_balance(self):
        counts = w.blank()
        counts["held"].update(n=12, only=[0, 3])
        counts["switched"].update(n=4, only=[1, 0])
        out = w.edit_flags(counts, "internal")
        self.assertTrue(out["internal_only_equal"])
        self.assertTrue(out["internal_held_only_lost"])
        self.assertTrue(out["internal_switched_only_correct"])
        counts["held"]["only"] = [0, 2]
        self.assertTrue(w.edit_flags(counts, "internal")["internal_only_positive"])
        counts["held"]["n"] = 0
        with self.assertRaises(ValueError):
            w.edit_flags(counts, "internal")

    def test_roles(self):
        probes = {"signal": [[[0, 1, 0, 0], [1, 0, 0, 1]]] * 2}
        p = {
            "action": [[[1, 2], [0, 3]]] * 8,
            "bits": [[[[0, 1], [1, 0]], [[1, 1], [1, 0]]]] * 8,
            "route": [[[[1, 1], [2, 2]], [[0, 0], [0, 0]]]] * 8,
        }
        pred = {arm: p for arm in (*w.TRACK, "offNext", "removed")}
        raw = {
            tag + "_" + k: v
            for tag in (
                "editNew",
                "editAgain",
                "editUndo",
                "revised_full",
                "revised_removed",
                "revised_offNext",
            )
            for k, v in p.items()
        }
        raw["lengths"] = [2] * 8
        raw["nonzero"] = [[True, True]] * 8
        for k in w.TRACK:
            raw["chosen_" + k] = [[[[[1, 3, 2, 3, 0, 1, 5]] * 2] * 2] * 2] * 8
        raw["isolatedLengths"] = [3] * 8
        raw["isolatedIndex"] = [0, 1] * 4
        work = w.observed_work(pred, probes, raw)
        self.assertEqual(work["full"]["commands"], 48)
        self.assertEqual(work["full"]["rows"], 96 + 240)
        self.assertEqual(work["full"]["cached"], 96 + 30)
        targets = {"actual": [[0, 1], [1, 0]], "switch": [[1, 0], [0, 1]]}
        raw["editNew_bits"] = [[[[0, 0], [1, 0]], [[1, 1], [1, 0]]]] * 8
        out = w.revision(pred, probes, raw, [7] * 8, targets)
        self.assertEqual(set(out), w.OBSERVED_FLAGS)
        self.assertTrue(out["internal_switched_only_correct"])
        self.assertTrue(out["internal_held_only_lost"])
        self.assertTrue(out["internal_only_equal"])
        self.assertFalse(out["full_switched_only_correct"])
        self.assertTrue(all(type(v) is bool for v in out.values()))

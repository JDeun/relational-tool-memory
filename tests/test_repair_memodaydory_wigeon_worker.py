import unittest
from pathlib import Path

import rtm_repair_memodaydory_wigeon_worker as w
from rtm_repair_memodaydory_goldeneye_grade import FLAG_COUNT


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
            FLAG_COUNT
            + w.EXTRA_COUNT
            + len(w.STATE_FLAGS | w.READ_FLAGS | w.OBSERVED_FLAGS),
            627,
        )

    def test_path(self):
        self.assertEqual(w.REGISTER, "1765f2043cc1a3ea62c13e7b3286f7418d8f56c9")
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

    def test_directions(self):
        arms = {
            "full": {"after": 5, "familiar": 2, "unseen": 3},
            "emb": {"after": 5, "familiar": 3, "unseen": 2},
            "internal": {"after": 2},
            "output": {"after": 1},
            "removed": {"after": 3},
        }
        result = w.extra_flags({"arms": arms})
        self.assertEqual(len(result), 15)
        self.assertEqual(
            {k for k, v in result.items() if v},
            {
                "fullVsEmbEqual_all",
                "fullVsEmbWorse_familiar",
                "fullVsEmbBetter_unseen",
                "internalVsOutputBetter_all",
                "internalVsRemovedWorse_all",
            },
        )

    def test_actual_nonzero(self):
        probes = {"signal": [[[0, 1, 0, 0], [1, 0, 0, 1]]]}
        pred = {
            "action": [[[1, 1], [0, 0]]] * 2,
            "bits": [[[[0, 1], [0, 1]], [[1, 1], [1, 1]]]] * 2,
            "route": [
                [[[2, 0], [0, 0]], [[0, 0], [3, 3]]],
                [[[0, 1], [0, 0]], [[0, 0], [0, 0]]],
            ],
        }
        raw = {
            name + "_" + field: value
            for name in ("editNew", "editUndo", "editAgain")
            for field, value in pred.items()
        }

        def check(mask):
            raw["nonzero"] = mask
            out = w.revision({"internal": pred}, probes, raw, [0, 0])
            self.assertEqual(set(out), w.OBSERVED_FLAGS)
            return out["observedNonzero"]

        self.assertFalse(check([True, False]))
        self.assertTrue(check([False, True]))
        with self.assertRaises(ValueError):
            check([True])

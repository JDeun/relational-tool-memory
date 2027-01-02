import unittest
from pathlib import Path

import rtm_repair_memodaydory_goldeneye_worker as w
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
            FLAG_COUNT + len(w.STATE_FLAGS | w.READ_FLAGS | w.OBSERVED_FLAGS), 611
        )

    def test_path(self):
        self.assertEqual(w.REGISTER, "413d9fb078a2bda795d22ffcbc90d22fc7c6f683")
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

import unittest
from pathlib import Path

import rtm_repair_memodaydory_dovekie_worker as w
from rtm_repair_memodaydory_dovekie_grade import FLAG_COUNT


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
        self.assertEqual(FLAG_COUNT + len(w.STATE_FLAGS | w.READ_FLAGS), 295)

    def test_path(self):
        self.assertEqual(w.REGISTER, "3b0d3e845407feba668a81ea7ac09b116f93a6a7")
        with self.assertRaises(ValueError):
            w.run("seed", Path("missing"), Path("other"))

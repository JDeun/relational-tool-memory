"""Public digest checks and stage input isolation, using no benchmark rows."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import rtm_repair_memodaydory_luff_worker as worker


class StageTests(unittest.TestCase):
    def test_public_must_match_closed_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            private = Path(tmp)
            root = private / "archive"
            root.mkdir()
            before = []
            for phase, (needed, outputs) in worker.PHASES.items():
                self.assertTrue(
                    set(needed).issubset(
                        {x for stage in before for x in worker.PHASES[stage][1]}
                    )
                )
                worker.check_public(root, before, private)
                lines = []
                for name in outputs:
                    blob = ("synthetic-" + name).encode("ascii")
                    (private / name).write_bytes(blob)
                    lines.append(hashlib.sha256(blob).hexdigest() + "  " + name + "\n")
                (root / (phase + ".sha256")).write_text("".join(lines))
                before.append(phase)
            worker.check_public(root, before, private)
            (private / "reads.json").write_bytes(b"disagree")
            with self.assertRaises(ValueError):
                worker.check_public(root, before, private)
            (root / "other.txt").write_text("unlisted")
            with self.assertRaises(ValueError):
                worker.check_public(root, before)

    def test_scoring_and_training_separate(self):
        self.assertEqual(worker.PHASES["fit"][0], ["training.json", "capture.npz"])
        self.assertEqual(
            worker.PHASES["capture"][0],
            ["prompts.json", "history.json", "training.json"],
        )
        self.assertLess(
            list(worker.PHASES).index("fit"), list(worker.PHASES).index("targets")
        )
        with self.assertRaises(ValueError):
            worker.checked({"wrong": True}, worker.STATE_FLAGS)
        with self.assertRaises(ValueError):
            worker.checked({"same": 1}, {"same"})

    def test_no_live_measurement_for_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            (dest / "seed.bin").write_bytes(bytes(32))
            with patch(
                "rtm_repair_memodaydory_luff_device.build", return_value=([], {}, None)
            ) as gen:
                worker.device("prompts", dest, dest)
                self.assertEqual(
                    [c.args[1:] for c in gen.call_args_list],
                    [(True, "visible"), (False, "visible")],
                )
            self.assertFalse((dest / "targets.json").exists())

"""Check CLEAT stage separation with mock files, never call live panels."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import rtm_repair_memodaydory_cleat_worker as worker


class CleatWorker(unittest.TestCase):
    def test_allowlists(self):
        phases = list(worker.PHASES)
        self.assertLess(phases.index("fit"), phases.index("probes"))
        self.assertLess(phases.index("probes"), phases.index("targets"))
        self.assertEqual(worker.PHASES["fit"][0], ["training.json", "capture.npz"])
        self.assertEqual(
            set(worker.PHASES["capture"][0]),
            {"training.json", "prompts.json", "history.json"},
        )
        self.assertEqual(len(worker.READ_FLAGS | worker.STATE_FLAGS), 18)
        with self.assertRaises(ValueError):
            worker.checked({"onlySlotChanged": 1}, worker.STATE_FLAGS)
        with self.assertRaises(ValueError):
            worker.run("seed", Path("stale"), Path("other-registration"))

    def test_inputs_do_not_observe_either_live_channel(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "seed.bin").write_bytes(bytes(32))
            with patch(
                "rtm_repair_memodaydory_cleat_device.build", return_value=([], {}, None)
            ) as build:
                worker.device("prompts", p, p)
                self.assertEqual(
                    [call.args[1:] for call in build.call_args_list],
                    [(True, "visible"), (False, "visible")],
                )
            self.assertEqual(
                {f.name for f in p.iterdir()},
                {"seed.bin", "history.json", "prompts.json"},
            )

    def test_training_has_no_meta_and_mismatched_inputs_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "seed.bin").write_bytes(bytes(32))
            worker.put(p, "prompts.json", ["fixture"])
            worker.put(p, "history.json", [{}, {}])
            with patch(
                "rtm_repair_memodaydory_cleat_device.build",
                return_value=(["fixture"], {}, {"calls": [], "meta": [1]}),
            ):
                worker.device("train", p, p)
                self.assertEqual(worker.read(p, "training.json"), {"calls": []})
                with self.assertRaises(ValueError):
                    worker.device("probes", p, p)
                self.assertFalse((p / "probes.json").exists())

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from qwen_joint_pair_receipts import STAGES, ReceiptWriter, binding, complete_payload, publish, read_receipts, validate


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.root = Path(directory) / "receipts"
        self.binding = binding("a" * 64, "b" * 40, "cpu-check")

    def test_each_completed_stage_reads_as_a_prefix(self):
        writer = ReceiptWriter(self.root, self.binding)
        self.assertEqual(read_receipts(self.root, self.binding), [])
        for i, stage in enumerate(STAGES, 1):
            if stage.endswith("-fit"):
                writer.fit(stage.removesuffix("-fit"), lambda: float(i), {"step": i},
                           {"projection": torch.tensor([i], dtype=torch.float32)})
            else:
                writer.record(stage, float(i), {"step": i})
            prefix = read_receipts(self.root, self.binding)
            self.assertEqual(tuple(row["stage"] for row in prefix), STAGES[:i])
            if i < len(STAGES):
                with self.assertRaises(AssertionError):
                    complete_payload(prefix)
        self.assertEqual(complete_payload(prefix)["seconds"], float(len(STAGES)))

    def test_other_runs_missing_stages_and_modified_weights_are_rejected(self):
        writer = ReceiptWriter(self.root, self.binding)
        writer.record("loaded", 0, {})
        writer.fit("addressed", lambda: 1, {}, {"projection": torch.zeros(1)})
        writer.record("addressed-held", 2, [])
        rows = read_receipts(self.root, self.binding)
        for key, replacement in {"model": "other", "revision": "other", "source": "a" * 40,
                                 "fixtureDigest": "b" * 64, "attempt": "new-attempt"}.items():
            changed = {**rows[1], "binding": {**self.binding, key: replacement}}
            with self.subTest(key=key), self.assertRaisesRegex(AssertionError, "foreign receipt"):
                validate([rows[0], changed], self.binding)
        with self.assertRaisesRegex(AssertionError, "incomplete receipt prefix"):
            validate([rows[0], rows[2]], self.binding)
        with (self.root / "addressed.pt").open("ab") as artifact:
            artifact.write(b"extra bytes")
        with self.assertRaisesRegex(AssertionError, "weight digest"):
            read_receipts(self.root, self.binding)

    def test_continuation_binds_the_parent_and_requires_replay_first(self):
        resumed = binding("a" * 64, "b" * 40, "cpu-check", "c" * 64)
        writer = ReceiptWriter(self.root, resumed)
        writer.record("loaded", 0, {})
        with self.assertRaisesRegex(AssertionError, "receipt order"):
            writer.record("text-fit", 1, {})
        writer.record("internal-replay", 1, {"passed": True})
        self.assertEqual(read_receipts(self.root, resumed)[-1]["stage"], "internal-replay")
        with self.assertRaisesRegex(AssertionError, "foreign receipt"):
            read_receipts(self.root, {**resumed, "parentDigest": "d" * 64})

    def test_interrupted_publish_has_no_final_name_and_existing_name_is_exclusive(self):
        self.root.mkdir()
        completed = self.root / "loaded.json"
        with patch("qwen_joint_pair_receipts.os.link", side_effect=OSError("interrupt")):
            with self.assertRaisesRegex(OSError, "interrupt"):
                publish(completed, b"new receipt")
        self.assertEqual(list(self.root.iterdir()), [])
        publish(completed, b"first receipt")
        with self.assertRaises(FileExistsError):
            publish(completed, b"second receipt")
        self.assertEqual(completed.read_bytes(), b"first receipt")

    def test_a_process_exit_leaves_a_completed_stage_and_ignores_an_orphan_fit(self):
        program = (
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "from qwen_joint_pair_receipts import ReceiptWriter, publish\n"
            "root = Path(sys.argv[1])\n"
            "ReceiptWriter(root, json.loads(sys.argv[2])).record('loaded', 0, {})\n"
            "publish(root / 'addressed.pt', b'orphan fit')\n"
            "os._exit(77)\n"
        )
        result = subprocess.run([sys.executable, "-c", program, str(self.root), json.dumps(self.binding)],
                                cwd=Path(__file__).parent, check=False)
        self.assertEqual(result.returncode, 77)
        self.assertEqual([row["stage"] for row in read_receipts(self.root, self.binding)], ["loaded"])


if __name__ == "__main__":
    unittest.main()

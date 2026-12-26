"""Exercise the two-process capture launcher with local stand-ins only."""

import fcntl
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import rtm_repair_parallel_capture as launcher
from rtm_repair_parallel_capture import run

_SCRIPT = "rtm_repair_memodayecho_run.py"
_CHILD = """import fcntl
import sys
import time
from pathlib import Path

mode = "overlap"
model, checkpoint, source, output = sys.argv[1:]
if model not in ("qwen", "gemma") or Path.cwd().name != model:
    raise RuntimeError("wrong model directory")
if (source, output) != ("input", "out") or Path(sys.argv[0]).parent != Path("input"):
    raise RuntimeError("unexpected command paths")
if Path(checkpoint).resolve() != Path.cwd().parents[1] / ("checkpoint-" + model):
    raise RuntimeError("wrong checkpoint")
print("capture-" + model)
print("diagnostic-" + model, file=sys.stderr)

if mode in ("overlap", "serial"):
    with (Path("..") / "rtm-ordered-gpu.lock").open("r") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise RuntimeError("launcher released lock before child exit")
if mode == "overlap":
    other = "gemma" if model == "qwen" else "qwen"
    Path("started").touch()
    deadline = time.monotonic() + 4
    while not (Path("..") / other / "started").exists():
        if time.monotonic() >= deadline:
            raise RuntimeError("sibling did not start concurrently")
        time.sleep(0.01)
if mode == "serial":
    if model == "qwen":
        if Path("../gemma/run.log").exists():
            raise RuntimeError("Gemma started too early")
    elif not Path("../qwen/finished").exists():
        raise RuntimeError("Qwen did not finish before Gemma started")
if mode == "late-output" and model == "qwen":
    Path("../gemma/out/rtm-autoresearch-1-prefix-repair-test-gemma.json").write_text("preserve")
if mode == "late-script" and model == "qwen":
    (Path("../gemma") / sys.argv[0]).write_text("changed")

dest = Path(output) / ("rtm-autoresearch-1-prefix-repair-test-" + model)
if mode != "missing-json-" + model and mode != "empty-" + model:
    dest.with_suffix(".json").write_text("{}")
if mode != "missing-npz-" + model and mode != "empty-" + model:
    dest.with_suffix(".npz").write_bytes(model.encode())
if mode == "zero-" + model:
    dest.with_suffix(".npz").write_bytes(b"")
if mode == "late-summary-" + model:
    Path("pair-summary.json").write_text("preserve")
if mode == "fail-" + model:
    sys.exit(7)
if mode == "serial":
    Path("finished").touch()
"""


class ParallelCaptureTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()

    def prepare(self, name="runtime", mode="overlap"):
        self.root = self.base / name
        self.qwen, self.gemma = self.root / "qwen", self.root / "gemma"
        self.paths = {}
        for folder in (self.qwen, self.gemma):
            (folder / "input").mkdir(parents=True)
            (folder / "out").mkdir()
            (folder / "input" / _SCRIPT).write_text(
                _CHILD.replace('mode = "overlap"', f'mode = "{mode}"')
            )
            checkpoint = self.base / ("checkpoint-" + folder.name)
            checkpoint.mkdir(exist_ok=True)
            self.paths[folder.name + "_path"] = checkpoint

    def launch(self, *, serial=False):
        return run(
            self.root, _SCRIPT, self.qwen, self.gemma, serial=serial, **self.paths
        )

    def cli(self):
        return [
            sys.executable,
            launcher.__file__,
            self.root,
            _SCRIPT,
            self.qwen,
            self.gemma,
            "--qwen-path",
            self.paths["qwen_path"],
            "--gemma-path",
            self.paths["gemma_path"],
        ]

    def assert_no_summary(self):
        for folder in (self.qwen, self.gemma):
            self.assertFalse((folder / "pair-summary.json").exists())
            self.assertFalse(list(folder.glob(".pair-summary-*")))

    def assert_not_started(self):
        for folder in (self.qwen, self.gemma):
            self.assertFalse((folder / "started").exists())
            self.assertFalse((folder / "run.log").exists())
            self.assertFalse(list((folder / "out").iterdir()))

    def test_parallel_children_hold_lock_and_keep_logs_separate(self):
        self.prepare()
        result = self.launch()
        self.assertEqual(set(result), {"qwen", "gemma"})
        for folder, sibling in ((self.qwen, self.gemma), (self.gemma, self.qwen)):
            summary = json.loads((folder / "pair-summary.json").read_text())
            self.assertEqual(summary["captures"], result)
            self.assertTrue((folder / "started").exists())
            log = (folder / "run.log").read_text()
            self.assertIn("capture-" + folder.name, log)
            self.assertIn("diagnostic-" + folder.name, log)
            self.assertNotIn("capture-" + sibling.name, log)
            stem = "rtm-autoresearch-1-prefix-repair-test-" + folder.name
            self.assertEqual((folder / "out" / (stem + ".json")).read_text(), "{}")
            self.assertEqual(
                (folder / "out" / (stem + ".npz")).read_bytes(), folder.name.encode()
            )
        with (self.root / "rtm-ordered-gpu.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_cli_summary_is_identical_to_stdout_and_outside_capture(self):
        self.prepare()
        result = subprocess.run(self.cli(), capture_output=True, check=True, timeout=20)
        info = json.loads(result.stdout)
        self.assertEqual(set(info), {"wallSeconds", "captures"})
        self.assertEqual(set(info["captures"]), {"qwen", "gemma"})
        for folder in (self.qwen, self.gemma):
            self.assertEqual((folder / "pair-summary.json").read_bytes(), result.stdout)
            self.assertFalse(list(folder.glob(".pair-summary-*")))
            capture = info["captures"][folder.name]
            self.assertGreater(capture["seconds"], 0)
            self.assertGreaterEqual(info["wallSeconds"], capture["seconds"])
            files = list((folder / "out").iterdir())
            self.assertEqual(len(files), 2)
            self.assertEqual(
                capture["sha256"],
                {
                    path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in files
                },
            )

    def test_serial_cli_keeps_lock_and_runs_qwen_before_gemma(self):
        self.prepare(mode="serial")
        result = subprocess.run(
            [*self.cli(), "--serial"], capture_output=True, check=True, timeout=20
        )
        info = json.loads(result.stdout)
        self.assertEqual(set(info["captures"]), {"qwen", "gemma"})
        elapsed = sum(v["seconds"] for v in info["captures"].values())
        self.assertGreaterEqual(info["wallSeconds"], elapsed)
        for folder in (self.qwen, self.gemma):
            self.assertTrue((folder / "finished").is_file())
            self.assertEqual((folder / "pair-summary.json").read_bytes(), result.stdout)
        with (self.root / "rtm-ordered-gpu.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_serial_rejects_conflicts_before_launch(self):
        self.prepare(mode="serial")
        with (self.root / "rtm-ordered-gpu.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                self.launch(serial=True)
        self.assert_not_started()
        self.assert_no_summary()
        existing = self.gemma / "out" / "prior.npz"
        existing.write_bytes(b"preserve")
        with self.assertRaises(FileExistsError):
            self.launch(serial=True)
        self.assertEqual(existing.read_bytes(), b"preserve")
        self.assertFalse((self.qwen / "run.log").exists())
        self.assert_no_summary()

    def test_serial_failure_stops_without_summary(self):
        for mode in ("fail-qwen", "missing-json-qwen", "fail-gemma", "zero-gemma"):
            with self.subTest(mode=mode):
                self.prepare(mode, mode)
                with self.assertRaises(RuntimeError):
                    self.launch(serial=True)
                self.assert_no_summary()
                self.assertTrue((self.qwen / "run.log").exists())
                self.assertEqual(
                    (self.gemma / "run.log").exists(), mode.endswith("gemma")
                )
                with (self.root / "rtm-ordered-gpu.lock").open("a+") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_serial_rechecks_second_staging(self):
        for mode, error in (
            ("late-output", FileExistsError),
            ("late-script", ValueError),
        ):
            with self.subTest(mode=mode):
                self.prepare(mode, mode)
                with self.assertRaises(error):
                    self.launch(serial=True)
                self.assert_no_summary()
                self.assertFalse((self.gemma / "run.log").exists())
                if mode == "late-output":
                    (existing,) = (self.gemma / "out").iterdir()
                    self.assertEqual(existing.read_text(), "preserve")

    def test_cli_closed_stdout_still_leaves_both_summaries(self):
        self.prepare()
        with subprocess.Popen(
            self.cli(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        ) as process:
            process.stdout.close()
            process.wait(timeout=20)
        qwen = (self.qwen / "pair-summary.json").read_bytes()
        self.assertEqual(qwen, (self.gemma / "pair-summary.json").read_bytes())
        self.assertEqual(set(json.loads(qwen)["captures"]), {"qwen", "gemma"})

    def test_summary_conflict_rejected_before_either_launch(self):
        for name in ("qwen", "gemma"):
            with self.subTest(name=name):
                self.prepare(name)
                path = self.root / name / "pair-summary.json"
                path.write_bytes(b"preserve")
                with self.assertRaises(FileExistsError):
                    self.launch()
                self.assert_not_started()
                self.assertEqual(path.read_bytes(), b"preserve")
                self.assertEqual(list(self.root.glob("*/pair-summary.json")), [path])

    def test_late_conflict_preserves_existing_file_and_rolls_back_first_link(self):
        self.prepare(mode="late-summary-gemma")
        with self.assertRaises(FileExistsError):
            self.launch()
        self.assertFalse((self.qwen / "pair-summary.json").exists())
        self.assertEqual((self.gemma / "pair-summary.json").read_text(), "preserve")
        self.assertFalse(list(self.root.glob("*/.pair-summary-*")))

    def test_preexisting_lock_blocks_both_children(self):
        self.prepare()
        with (self.root / "rtm-ordered-gpu.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                self.launch()
        self.assert_not_started()
        self.assert_no_summary()

    def test_repeated_directories_or_different_programs(self):
        self.prepare()
        with self.assertRaises(ValueError):
            run(self.root, _SCRIPT, self.qwen, self.qwen, **self.paths)
        self.assert_not_started()
        (self.gemma / "input" / _SCRIPT).write_text(_CHILD + "\n")
        with self.assertRaises(ValueError):
            self.launch()
        self.assert_not_started()

    def test_refuses_to_overwrite_outputs_and_logs(self):
        for name in ("out/previous.npz", "run.log"):
            with self.subTest(existing=name):
                self.prepare(name.replace("/", "-"))
                existing = self.gemma / name
                existing.write_bytes(b"preserve")
                with self.assertRaises(FileExistsError):
                    self.launch()
                self.assertEqual(existing.read_bytes(), b"preserve")
                self.assertFalse((self.qwen / "started").exists())
                self.assertFalse((self.gemma / "started").exists())

    def test_nonzero_even_after_both_outputs_written(self):
        for model in ("qwen", "gemma"):
            with self.subTest(failing=model):
                self.prepare(model, "fail-" + model)
                with self.assertRaisesRegex(
                    RuntimeError, model + " failed with exit 7"
                ):
                    self.launch()
                self.assert_no_summary()
                for folder in (self.qwen, self.gemma):
                    self.assertEqual(len(list((folder / "out").iterdir())), 2)
                with (self.root / "rtm-ordered-gpu.lock").open("a+") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_missing_or_partial_output(self):
        for mode in (
            "empty-qwen",
            "missing-json-gemma",
            "missing-npz-qwen",
            "zero-gemma",
        ):
            with self.subTest(mode=mode):
                self.prepare(mode, mode)
                with self.assertRaisesRegex(RuntimeError, "incomplete capture"):
                    self.launch()
                self.assert_no_summary()


if __name__ == "__main__":
    unittest.main()

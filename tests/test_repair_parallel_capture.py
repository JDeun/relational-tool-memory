"""Exercise the two-process capture launcher with local stand-ins only."""

import fcntl
import tempfile
import unittest
from pathlib import Path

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

if mode == "overlap":
    with (Path("..") / "rtm-ordered-gpu.lock").open("r") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise RuntimeError("launcher released lock before child exit")
    other = "gemma" if model == "qwen" else "qwen"
    Path("started").touch()
    deadline = time.monotonic() + 4
    while not (Path("..") / other / "started").exists():
        if time.monotonic() >= deadline:
            raise RuntimeError("sibling did not start concurrently")
        time.sleep(0.01)

dest = Path(output) / ("rtm-autoresearch-1-prefix-repair-test-" + model)
if mode != "missing-json-" + model and mode != "empty-" + model:
    dest.with_suffix(".json").write_text("{}")
if mode != "missing-npz-" + model and mode != "empty-" + model:
    dest.with_suffix(".npz").write_bytes(model.encode())
if mode == "fail-" + model:
    sys.exit(7)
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

    def launch(self):
        return run(self.root, _SCRIPT, self.qwen, self.gemma, **self.paths)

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

    def test_preexisting_lock_blocks_both_children(self):
        self.prepare()
        with (self.root / "rtm-ordered-gpu.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                self.launch()
        self.assert_not_started()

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
                for folder in (self.qwen, self.gemma):
                    self.assertEqual(len(list((folder / "out").iterdir())), 2)
                with (self.root / "rtm-ordered-gpu.lock").open("a+") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_missing_or_partial_output(self):
        for mode in ("empty-qwen", "missing-json-gemma", "missing-npz-qwen"):
            with self.subTest(mode=mode):
                self.prepare(mode, mode)
                with self.assertRaisesRegex(RuntimeError, "incomplete capture"):
                    self.launch()


if __name__ == "__main__":
    unittest.main()

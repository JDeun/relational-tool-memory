"""CPU worker tests with entirely synthetic text, batches and measurements."""

import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_pulse_run as worker


class ToyTokenizer:
    @staticmethod
    def from_file(path):
        if Path(path).name != "tokenizer.json":
            raise ValueError("Wrong tokenizer path")
        return ToyTokenizer()

    def decode(self, ids):
        vocab = {20: "\nUse only", 21: " record", 22: " A.", 23: " B", 24: " C"}
        return "".join(vocab.get(i, "?") for i in ids)


class Inline:
    """Run exactly the child target without forking or launching a device."""

    def __init__(self, target, args):
        self.target, self.args = target, args
        self.exitcode = None

    def start(self):
        self.target(*self.args)
        self.exitcode = 0

    def join(self):
        if self.exitcode is None:
            raise AssertionError("Joined before start")


@unittest.skipIf(torch is None, "requires torch")
class PulseRun(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.out = self.root / "out"
        self.out.mkdir()
        self.enterContext(
            patch.dict(
                sys.modules, {"tokenizers": SimpleNamespace(Tokenizer=ToyTokenizer)}
            )
        )
        self.tok = torch.zeros(8, 8, 13, dtype=torch.long)
        self.marks = torch.empty(8, 8, 3, dtype=torch.long)
        self.positions = np.empty((8, 8), np.int64)
        for b, j in np.ndindex(8, 8):
            pos = 6 + ((b + j // 2) % 3)
            self.positions[b, j] = pos
            self.tok[b, j, : pos - 2] = b + 1
            self.tok[b, j, pos - 2 : pos + 3] = torch.tensor(
                [20, 21, 22 + j % 2, 25, 26]
            )
            a, z = 1, pos - 3
            self.marks[b, j] = torch.tensor(
                [pos + 2, a, z] if j % 2 == 0 else [pos + 2, z, a]
            )

    def test_choice_requires_the_correct_intervention_token(self):
        actual = worker.check_choice(self.root, self.tok, self.marks)
        np.testing.assert_array_equal(actual, self.positions)
        for kind in ("identical", "report", "answer", "wrong", "reversed", "phrase"):
            tokens = self.tok.clone()
            if kind in ("identical", "answer"):
                tokens[0, 1] = tokens[0, 0]
            if kind == "answer":
                tokens[0, 1, 8] = 28
            elif kind == "report":
                tokens[0, 1, 3] = 29
            elif kind == "wrong":
                tokens[0, 1, 6] = 24
            elif kind == "reversed":
                tokens[0, :2] = tokens[0, :2].flip(0)
            elif kind == "phrase":
                tokens[0, :2, 4] = 29
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                worker.check_choice(self.root, tokens, self.marks)

    def test_schedule_permutations(self):
        order = worker.schedule()
        self.assertEqual(order.shape, (8, 12))
        np.testing.assert_array_equal(order, worker.schedule())
        np.testing.assert_array_equal(
            np.sort(order, axis=1), np.tile(np.arange(12), (8, 1))
        )
        self.assertGreater(len(np.unique(order, axis=0)), 1)

    def prepare(self):
        self.enterContext(patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(torch, "set_num_threads"))
        self.enterContext(patch.object(worker, "rss", return_value=1024))
        self.enterContext(
            patch.object(
                worker.resource, "getrusage", return_value=SimpleNamespace(ru_maxrss=3)
            )
        )
        self.enterContext(
            patch.object(worker, "perf_counter_ns", side_effect=range(0, 10000, 11))
        )
        self.enterContext(
            patch.object(
                worker.mp, "get_context", return_value=SimpleNamespace(Process=Inline)
            )
        )
        self.text = np.array([[f"Q{i}", f"left{i}", f"right{i}"] for i in range(32)])
        self.q = self.root / "questions.npz"
        self.weights = self.root / "weights.npz"
        np.savez(self.q, text=self.text)
        np.savez(self.weights, dummy=np.ones(1, np.float32))
        self.enterContext(patch.object(worker, "QUESTIONS", worker.io.sha(self.q)))
        self.enterContext(patch.object(worker, "WEIGHTS", worker.io.sha(self.weights)))
        self.pack = self.enterContext(
            patch.object(worker, "pack", return_value=(self.tok, self.marks))
        )
        self.params = {name: object() for name in worker.ARMS[:5]}
        self.params["base"] = None
        self.enterContext(patch.object(worker, "parameters", return_value=self.params))
        self.calls = []

        def evaluate(tokens, marks, j, params):
            b = int(tokens[0, 0]) - 1
            self.calls.append((b, j, params))
            diag = torch.zeros(8, 5)
            if j >= 5:
                diag[:, -1] = marks[:, 0] - 2
            self.net.final_delta = None
            self.net.diagnostic_ns = 3 if j >= 5 else 0
            if j in (8, 9):
                self.net.final_delta = (
                    torch.arange(48, dtype=torch.float32).reshape(8, 2, 3) + 100 * b + j
                )
            return torch.arange(8, dtype=torch.float32) + 1000 * j + 10 * b, diag

        self.net = SimpleNamespace(
            start=1,
            end=3,
            c={
                "layer_types": ["linear_attention", "mlp", "linear_attention"],
                "linear_num_value_heads": 2,
                "linear_value_head_dim": 3,
            },
            evaluate=evaluate,
        )
        self.load = self.enterContext(
            patch.object(worker.Pulse, "load", return_value=self.net)
        )

    def test_complete_inline_run_and_archive_integrity(self):
        self.prepare()
        worker.main(self.root, self.out)
        self.load.assert_called_once_with(self.root, chunk=2)
        np.testing.assert_array_equal(self.pack.call_args.args[1], self.text)
        order = worker.schedule()
        expected = [(0, 0), *((b, int(j)) for b, row in enumerate(order) for j in row)]
        self.assertEqual([(b, j) for b, j, _ in self.calls], expected)
        self.assertEqual(len(self.calls), 97)
        for _, j, value in self.calls:
            source = "ridge_strongX" if j == 11 else worker.ARMS[j]
            self.assertIs(value, self.params.get(source))
        manifest = self.out / "pulse.json"
        meta = json.loads(manifest.read_text())
        self.assertEqual(meta["layerIndex"], 2)
        self.assertEqual(meta["questions"], worker.io.sha(self.q))
        self.assertEqual(meta["weights"], worker.io.sha(self.weights))
        self.assertEqual(meta["raw"], worker.io.sha(self.out / "pulse.npz"))
        digest = worker.io.sha(manifest)
        capture = worker.io.load(manifest, digest)
        np.testing.assert_array_equal(capture["order"], order)
        np.testing.assert_array_equal(capture["position"], self.positions)
        np.testing.assert_array_equal(capture["lengths"], self.positions + 3)
        self.assertEqual(capture["scores"].shape, (12, 8, 4, 2))
        self.assertEqual(capture["diag"].shape, (12, 8, 8, 5))
        self.assertEqual(capture["last_vector"].shape, (2, 8, 8, 6))
        self.assertEqual(capture["last_vector"].dtype, np.float32)
        np.testing.assert_array_equal(capture["trace_ns"][:5], 0)
        np.testing.assert_array_equal(capture["trace_ns"][5:], 3)
        np.testing.assert_array_equal(
            capture["diag"][5:, :, :, -1], np.tile(self.positions, (7, 1, 1))
        )
        for j, b in np.ndindex(12, 8):
            np.testing.assert_array_equal(
                capture["scores"][j, b].ravel(), np.arange(8) + 1000 * j + 10 * b
            )
            with np.load(self.out / f"batch-{b}-{j}.npz", allow_pickle=False) as child:
                self.assertEqual("last_vector" in child.files, j in (8, 9))
                if j in (8, 9):
                    expected_vector = np.arange(48).reshape(8, 6) + 100 * b + j
                    np.testing.assert_array_equal(
                        child["last_vector"].reshape(8, -1), expected_vector
                    )
                    np.testing.assert_array_equal(
                        capture["last_vector"][j - 8, b], expected_vector
                    )
        for key, expected in (("baseline", 1024), ("peak", 3072), ("ns", 11)):
            np.testing.assert_array_equal(
                capture[key], np.full((12, 8), expected, np.int64)
            )
        with (self.out / "pulse.npz").open("ab") as stream:
            stream.write(b"altered")
        with self.assertRaises(ValueError):
            worker.io.load(manifest, digest)

    def test_fresh_cpu_output_required(self):
        self.prepare()
        with (
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}),
            self.assertRaises(RuntimeError),
        ):
            worker.main(self.root, self.out)
        marker = self.out / "existing"
        marker.write_text("retained")
        with self.assertRaises(RuntimeError):
            worker.main(self.root, self.out)
        self.assertEqual(marker.read_text(), "retained")
        self.load.assert_not_called()

    def test_wrong_injection_position_prevents_final_capture(self):
        self.prepare()
        evaluate = self.net.evaluate

        def misplaced(tokens, marks, j, params):
            scores, diag = evaluate(tokens, marks, j, params)
            if j == 7:
                diag[2, -1] += 1
            return scores, diag

        self.net.evaluate = misplaced
        with self.assertRaises((AssertionError, ValueError)):
            worker.main(self.root, self.out)
        self.assertFalse((self.out / "pulse.json").exists())
        self.assertFalse((self.out / "pulse.npz").exists())

    def test_hash_changes_and_extra_fields_fail_before_load(self):
        self.prepare()
        for path in (self.q, self.weights):
            original = path.read_bytes()
            path.write_bytes(original + b"changed")
            with self.assertRaises(ValueError):
                worker.main(self.root, self.out)
            path.write_bytes(original)
        for altered in (
            {"text": self.text, "extra": np.zeros(1)},
            {"text": self.text[:-1]},
            {"text": np.zeros((32, 3))},
        ):
            np.savez(self.q, **altered)
            with (
                patch.object(worker, "QUESTIONS", worker.io.sha(self.q)),
                self.assertRaises(ValueError),
            ):
                worker.main(self.root, self.out)
        self.load.assert_not_called()
        self.pack.assert_not_called()
        self.assertFalse(any(self.out.iterdir()))

"""Synthetic inline execution of the blinded paired-contrast worker."""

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
from test_repair_memodaydory_route_run import Inline

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_contrast_run as worker


CONTRASTS = (
    (42, "gated", False),
    (48, "gated", False),
    (42, "always", False),
    (42, "reverse", False),
    (42, "gated", True),
)
VECTOR_ARMS = (8, 10, 11, 12)
AMPLIFIED = (0, 2, 1)


@unittest.skipIf(torch is None, "requires torch")
class ContrastRun(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.out = self.root / "out"
        self.out.mkdir()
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
        self.tokenizer = object()
        factory = SimpleNamespace(from_file=lambda _: self.tokenizer)
        self.enterContext(
            patch.dict(sys.modules, {"tokenizers": SimpleNamespace(Tokenizer=factory)})
        )
        self.text = np.array([[f"q{i}", f"a{i}", f"b{i}"] for i in range(32)])
        self.questions = self.root / "questions.npz"
        self.weights = self.root / "weights.npz"
        self.frozen = self.root / "frozen.npz"
        np.savez(self.questions, text=self.text)
        np.savez(self.weights, fake=np.array([1]))
        np.savez(self.frozen, fake=np.array([2]))
        for path in (self.questions, self.weights, self.frozen):
            self.enterContext(
                patch.object(worker, path.stem.upper(), worker.io.sha(path))
            )
        self.tok = torch.zeros(8, 8, 20, dtype=torch.long)
        self.marks = torch.zeros(8, 8, 3, dtype=torch.long)
        self.spans = torch.zeros(8, 8, 2, 2, dtype=torch.long)
        self.positions = np.empty((8, 8), np.int64)
        for b, i in np.ndindex(8, 8):
            p = 11 + (b + i // 2) % 4
            self.positions[b, i] = p
            self.tok[b, i, : p + 4] = 1 + b
            self.tok[b, i, p] = 20 + i % 2
            a, z = [2, 4], [6, p - 3]
            if i % 2:
                a, z = z, a
            self.marks[b, i] = torch.tensor([p + 3, a[-1], z[-1]])
            self.spans[b, i] = torch.tensor([a, z])
        self.pack = self.enterContext(
            patch.object(worker, "pack", return_value=(self.tok, self.marks))
        )
        self.enterContext(
            patch.object(worker, "check_choice", return_value=self.positions)
        )
        self.locate = self.enterContext(
            patch.object(worker, "locate", return_value=self.spans.reshape(64, 2, 2))
        )
        self.prior = {name: object() for name in worker.ARMS[:5]}
        self.prior[worker.ARMS[0]] = None
        self.bound = {name: object() for name in worker.ARMS[5:7]}
        self.enterContext(patch.object(worker, "prior_params", return_value=self.prior))
        self.enterContext(patch.object(worker, "bw_params", return_value=self.bound))
        self.calls = []

        def score(tokens, marks, j):
            b = int(tokens[0, 0]) - 1
            self.assertTrue(torch.equal(tokens, self.tok[b]))
            self.assertTrue(torch.equal(marks, self.marks[b]))
            self.calls.append((b, j))
            return torch.arange(8, dtype=torch.float32) + 1000 * j + 10 * b

        def prior(net, tokens, marks, name, params):
            self.assertIs(net, self.net)
            self.assertIs(params, self.prior[name])
            return score(tokens, marks, worker.ARMS.index(name))

        def bound(net, tokens, marks, name, params):
            self.assertIs(net, self.net)
            self.assertIs(params, self.bound[name])
            return score(tokens, marks, worker.ARMS.index(name)), None

        def route(tokens, marks, spans, layer, policy, direct):
            self.assertEqual((layer, policy, direct), (33, "target", False))
            b = int(tokens[0, 0]) - 1
            self.assertTrue(torch.equal(spans, self.spans[b]))
            return score(tokens, marks, 7), None, None, None

        def contrast(tokens, marks, layer, policy, direct):
            j = 8 + CONTRASTS.index((layer, policy, direct))
            b = int(tokens[0, 0]) - 1
            vec = (
                torch.arange(8 * 3072, dtype=torch.float32).reshape(8, 3072)
                + 100 * b
                + j
            )
            diag = torch.arange(48, dtype=torch.float32).reshape(8, 6) + 100 * b + j
            return score(tokens, marks, j), vec, diag

        def amplify(scores):
            # A transformed path must rerun its specified source on this batch.
            b, source = self.calls[-1]
            j = 13 + AMPLIFIED.index(source)
            self.calls[-1] = (b, j)
            return scores + 1000 * (j - source)

        self.amplify = self.enterContext(
            patch.object(worker, "amplify", side_effect=amplify)
        )
        self.enterContext(patch.object(worker, "prior_apply", side_effect=prior))
        self.enterContext(patch.object(worker, "bound_apply", side_effect=bound))
        self.net = SimpleNamespace(route=route, contrast=contrast)
        self.load = self.enterContext(
            patch.object(worker.Contrast, "load", return_value=self.net)
        )

    def test_preflight_checks_inputs_without_loading_models(self):
        worker.main(self.root, self.out, True)
        self.pack.assert_called_once()
        self.locate.assert_called_once()
        tokenizer, text, tok, marks = self.locate.call_args.args
        self.assertIs(tokenizer, self.tokenizer)
        np.testing.assert_array_equal(text, self.text)
        self.assertTrue(torch.equal(tok, self.tok.reshape(64, -1)))
        self.assertTrue(torch.equal(marks, self.marks.reshape(64, 3)))
        self.load.assert_not_called()
        self.amplify.assert_not_called()
        self.assertFalse(self.calls)
        self.assertFalse(any(self.out.iterdir()))

    def test_inline_capture(self):
        worker.main(self.root, self.out)
        self.load.assert_called_once_with(self.root, chunk=2)
        self.assertEqual(self.amplify.call_count, 24)
        order = worker.schedule()
        np.testing.assert_array_equal(
            np.sort(order, axis=1), np.tile(np.arange(16), (8, 1))
        )
        expected = [(0, 0)] + [
            (b, int(j)) for b, perm in enumerate(order) for j in perm
        ]
        self.assertEqual(self.calls, expected)
        self.assertEqual(len(self.calls), 129)
        self.assertTrue((self.out / "warm.npz").is_file())
        self.assertEqual(len(list(self.out.glob("batch-*.npz"))), 128)
        manifest = self.out / "contrast.json"
        archive = self.out / "contrast.npz"
        meta = json.loads(manifest.read_text())
        for path in (self.questions, self.weights, self.frozen):
            self.assertEqual(meta[path.stem], worker.io.sha(path))
        self.assertEqual(meta["raw"], worker.io.sha(archive))
        self.assertEqual(meta["vectorArms"], list(VECTOR_ARMS))
        self.assertEqual(meta["scoreSources"], list(AMPLIFIED))
        self.assertEqual(meta["layers"], [r[0] for r in CONTRASTS])
        self.assertEqual(meta["policies"], [r[1] for r in CONTRASTS])
        digest = worker.io.sha(manifest)
        raw = worker.io.load(manifest, digest)
        self.assertNotIn("mass", raw)
        np.testing.assert_array_equal(raw["order"], order)
        np.testing.assert_array_equal(raw["position"], self.positions)
        np.testing.assert_array_equal(raw["lengths"], self.positions + 4)
        np.testing.assert_array_equal(raw["spans"], self.spans.numpy())
        for key, value in (("baseline", 1024), ("peak", 3072), ("ns", 11)):
            np.testing.assert_array_equal(
                raw[key], np.full((16, 8), value, np.int64), strict=True
            )
        for field, expected_shape in (
            ("scores", (16, 8, 4, 2)),
            ("diag", (5, 8, 8, 6)),
            ("vectors", (4, 8, 8, 3072)),
        ):
            self.assertEqual(raw[field].shape, expected_shape)
            self.assertEqual(raw[field].dtype, np.float32)
        for j, b in np.ndindex(16, 8):
            np.testing.assert_array_equal(
                raw["scores"][j, b].ravel(), np.arange(8) + 1000 * j + 10 * b
            )
            with np.load(self.out / f"batch-{b}-{j}.npz", allow_pickle=False) as record:
                self.assertNotIn("mass", record.files)
                self.assertEqual("vectors" in record.files, j in VECTOR_ARMS)
                self.assertEqual("diag" in record.files, 8 <= j <= 12)
                if 8 <= j <= 12:
                    diag = np.arange(48).reshape(8, 6) + 100 * b + j
                    np.testing.assert_array_equal(record["diag"], diag)
                    np.testing.assert_array_equal(raw["diag"][j - 8, b], diag)
                if j in VECTOR_ARMS:
                    vec = np.arange(8 * 3072).reshape(8, 3072) + 100 * b + j
                    np.testing.assert_array_equal(record["vectors"], vec)
                    np.testing.assert_array_equal(
                        raw["vectors"][VECTOR_ARMS.index(j), b], vec
                    )
        with archive.open("ab") as f:
            f.write(b"modified")
        with self.assertRaises(ValueError):
            worker.io.load(manifest, digest)

    def test_input_guards(self):
        for path in (self.questions, self.weights, self.frozen):
            original = path.read_bytes()
            path.write_bytes(original + b"x")
            with self.assertRaises(ValueError):
                worker.main(self.root, self.out)
            path.write_bytes(original)
        for fields in (
            {"text": self.text, "extra": np.ones(1)},
            {"text": self.text[:31]},
            {"text": np.zeros((32, 3))},
        ):
            np.savez(self.questions, **fields)
            with (
                patch.object(worker, "QUESTIONS", worker.io.sha(self.questions)),
                self.assertRaises(ValueError),
            ):
                worker.main(self.root, self.out)
        self.pack.assert_not_called()
        self.load.assert_not_called()
        self.assertFalse(any(self.out.iterdir()))

    def test_cpu_only_fresh_destination_and_valid_spans(self):
        with (
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}),
            self.assertRaises(RuntimeError),
        ):
            worker.main(self.root, self.out)
        self.locate.side_effect = ValueError("Ambiguous boundary")
        with self.assertRaises(ValueError):
            worker.main(self.root, self.out)
        self.assertFalse(any(self.out.iterdir()))
        marker = self.out / "existing"
        marker.write_text("keep")
        with self.assertRaises(RuntimeError):
            worker.main(self.root, self.out)
        self.assertEqual(marker.read_text(), "keep")
        self.load.assert_not_called()

    def test_nonfinite_contrast_diagnostic_blocks_publication(self):
        run = self.net.contrast

        def invalid(*args):
            scores, delta, diag = run(*args)
            diag[0, 3] = float("nan")
            return scores, delta, diag

        self.net.contrast = invalid
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            worker.main(self.root, self.out)
        self.assertFalse((self.out / "contrast.json").exists())
        self.assertFalse((self.out / "contrast.npz").exists())

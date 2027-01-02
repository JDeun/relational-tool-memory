"""Exercise all 24 worker paths with character tokens and an inline toy reader."""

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
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_isolate_run as worker


# Each row specifies the published name, parameter source, input path and policy.
PATHS = (
    ("base", 0, "prior", None),
    ("ridge_directX", 1, "prior", None),
    ("ridge_directZ", 2, "prior", None),
    ("ridge_strongX", 3, "prior", None),
    ("ridge_rtm", 4, "prior", None),
    ("bounded_directX", 5, "bound", None),
    ("boundedDrop_rtm", 6, "bound", None),
    ("memorySigned", 6, "agree", "signed"),
    ("isolatedGated", 6, "isolate", "gated"),
    ("isolatedPlain", 0, "isolate", "plain"),
    ("memoryGated", 6, "agree", "gated"),
    ("isolatedReverse", 6, "isolate", "reverse"),
    ("isolatedReadout", 6, "isolate", "readout"),
    ("pairedBase", 0, "prior", None),
    ("isolatedBase", 0, "isolate", "base"),
    ("isolatedMemory", 6, "isolate", "memory"),
    ("isolatedScalar", 6, "isolate", "scalar"),
    ("isolatedX", 1, "isolate", "directX"),
    ("pairedZ", 2, "prior", None),
    ("isolatedZ", 2, "isolate", "directZ"),
    ("isolatedBoundX", 5, "isolate", "boundedX"),
    ("isolatedPairedBase", 0, "isolate", "base"),
    ("isolatedPairedZ", 2, "isolate", "directZ"),
    ("isolatedSigned", 6, "isolate", "signed"),
)
VECTORS = (7, 8, 9, 10, 11, 12, 16, 23)
ISOLATED = tuple(j for j, p in enumerate(PATHS) if p[2] == "isolate")
AMPLIFIED = {13: 0, 16: 15, 18: 2, 21: 14, 22: 19}
GATES = np.repeat(np.array([0, 0.25, 0.75, 1], np.float32), 2)


class Characters:
    @staticmethod
    def from_file(_):
        return Characters()

    @staticmethod
    def encode(text, add_special_tokens=False):
        ids = {" Yes": [7], " No": [8]}.get(text, list(map(ord, text)))
        return SimpleNamespace(ids=ids, offsets=[(i, i + 1) for i in range(len(text))])

    @staticmethod
    def decode(ids):
        return "".join(map(chr, ids))


def scores(batch, path):
    return np.array([1, -1, 0, 4, 1, -2, 3, 3], np.float32) + 2 * path + batch / 8


def expected_scores(batch, path):
    if path not in AMPLIFIED:
        return scores(batch, path)
    original = scores(batch, AMPLIFIED[path]).reshape(4, 2).astype(float)
    gap = original[:, 0] - original[:, 1]
    coeff = GATES[::2] if path == 16 else abs(gap) / (abs(gap) + np.log(3))
    shift = gap * coeff / 2
    return (original + np.column_stack((shift, -shift))).ravel()


def prompts(text, single):
    rows, marks = [], []
    for question, left, right in text:
        for i, selected in enumerate((left, right)):
            start = "Answer Yes or No.\nRecord A: " + (selected if single else left)
            reports = start if single else start + "\nRecord B: " + right
            letter = "A" if single or i == 0 else "B"
            line = (
                reports + f"\nUse only record {letter}.\nQuestion: {question}\nAnswer:"
            )
            rows.append(torch.tensor([1, *map(ord, line)]))
            ends = [len(start), len(reports)]
            marks.append([len(line), *(ends[::-1] if i else ends)])
    return torch.nn.utils.rnn.pad_sequence(rows, batch_first=True), torch.tensor(marks)


@unittest.skipIf(torch is None, "requires torch")
class IsolateRun(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.out = self.root / "out"
        self.out.mkdir()
        self.enterContext(patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(core, "YN", (7, 8)))
        self.enterContext(patch.object(torch, "set_num_threads"))
        self.enterContext(patch.object(worker, "rss", return_value=1024))
        self.enterContext(
            patch.object(
                worker.resource, "getrusage", return_value=SimpleNamespace(ru_maxrss=3)
            )
        )
        self.enterContext(
            patch.object(
                worker.mp, "get_context", return_value=SimpleNamespace(Process=Inline)
            )
        )
        if "tokenizers" in sys.modules:
            self.addCleanup(
                sys.modules.__setitem__, "tokenizers", sys.modules["tokenizers"]
            )
        else:
            self.addCleanup(sys.modules.pop, "tokenizers", None)
        sys.modules["tokenizers"] = SimpleNamespace(Tokenizer=Characters)
        self.text = np.array(
            [[f"Q{i:02}", f"A{i:02}", f"long-B{i:02}"] for i in range(32)]
        )
        self.files = {}
        for name, fields in (
            ("questions", {"text": self.text}),
            ("weights", {"prior": [1]}),
            ("frozen", {"bound": [2]}),
        ):
            path = self.root / f"{name}.npz"
            np.savez(path, **fields)
            self.enterContext(patch.object(worker, name.upper(), worker.io.sha(path)))
            self.files[name] = path
        self.full = prompts(self.text, False)
        self.single = prompts(self.text, True)
        self.params = [None] + [object() for _ in range(6)]

        def maps(data, kind, paths):
            self.assertEqual(data.files, [kind])
            return {PATHS[j][0]: self.params[j] for j in paths}

        self.enterContext(
            patch.object(
                worker, "prior_params", side_effect=lambda f: maps(f, "prior", range(5))
            )
        )
        self.enterContext(
            patch.object(
                worker, "bw_params", side_effect=lambda f: maps(f, "bound", (5, 6))
            )
        )
        self.net = SimpleNamespace(
            agree=lambda *args: self.predict("agree", *args),
            isolate=lambda *args: self.predict("isolate", *args),
        )
        self.load = self.enterContext(
            patch.object(worker.Isolate, "load", return_value=self.net)
        )
        self.enterContext(
            patch.object(
                worker,
                "prior_apply",
                side_effect=lambda net, *args: self.predict("prior", *args)[0],
            )
        )
        self.enterContext(
            patch.object(
                worker,
                "bound_apply",
                side_effect=lambda net, *args: self.predict("bound", *args)[:2],
            )
        )
        self.calls = []
        self.events = []
        clock = iter(range(0, 10000, 11))
        original_measure = worker.measure
        original_select = worker.select

        def tick():
            self.events.append("tick")
            return next(clock)

        def select(tok, marks, spans):
            self.events.append("preflight" if len(tok) == 64 else "select")
            return original_select(tok, marks, spans)

        def measure(net, tok, marks, spans, j, params, file):
            b = 0 if file.stem == "warm" else int(file.stem.split("-")[1])
            self.assertIs(net, self.net)
            self.assertIs(params, self.params[PATHS[j][1]])
            self.calls.append((b, j))
            original_measure(net, tok, marks, spans, j, params, file)

        self.enterContext(patch.object(worker, "perf_counter_ns", side_effect=tick))
        self.select = self.enterContext(
            patch.object(worker, "select", side_effect=select)
        )
        self.verify = self.enterContext(
            patch.object(worker, "verify", wraps=worker.verify)
        )
        self.enterContext(patch.object(worker, "measure", side_effect=measure))

    def predict(self, kind, tokens, marks, name, params):
        b, j = self.calls[-1]
        _, source, path, policy = PATHS[j]
        self.assertEqual(kind, path)
        self.assertEqual(name, policy or PATHS[source][0])
        self.assertIs(params, self.params[source])
        self.events.append((b, j))
        ids, loc = self.single if kind == "isolate" else self.full
        torch.testing.assert_close(tokens, ids[8 * b : 8 * b + 8])
        torch.testing.assert_close(marks, loc[8 * b : 8 * b + 8])
        y = torch.from_numpy(scores(b, AMPLIFIED.get(j, j)))
        if j not in VECTORS:
            return y, None, None
        vec = torch.arange(8 * 3072, dtype=torch.float32).reshape(8, 3072) + 100 * b + j
        diag = torch.arange(48, dtype=torch.float32).reshape(8, 6) + 100 * b + j
        diag[:, 1] = torch.from_numpy(GATES)
        return y, vec, diag

    def test_preflight_uses_real_splice_and_verification_without_model(self):
        worker.main(self.root, self.out, True)
        self.verify.assert_called_once()
        self.select.assert_called_once()
        self.assertEqual(self.events, ["preflight"])
        self.load.assert_not_called()
        self.assertFalse(any(self.out.iterdir()))

    def test_dispatch_and_archived_measurements(self):
        worker.main(self.root, self.out)
        self.load.assert_called_once_with(self.root, chunk=2)
        self.verify.assert_called_once()
        rng = np.random.default_rng(978602)
        order = np.stack([rng.permutation(24) for _ in range(8)])
        expected = [(0, 0)] + [(b, int(j)) for b, row in enumerate(order) for j in row]
        self.assertEqual(self.calls, expected)
        events = ["preflight"]
        for b, j in expected:
            events.append("tick")
            if j in ISOLATED:
                events.append("select")
            events.extend([(b, j), "tick"])
        self.assertEqual(self.events, events)
        self.assertTrue((self.out / "warm.npz").is_file())
        self.assertEqual(len(list(self.out.glob("batch-*.npz"))), 192)
        self.assertEqual(worker.DIRECT, (1, 2, 3, 5, 13, 14, 17, 18, 19, 20, 21, 22))
        manifest = self.out / "isolate.json"
        archive = self.out / "isolate.npz"
        info = json.loads(manifest.read_text())
        self.assertEqual(info["raw"], worker.io.sha(archive))
        for key, path in self.files.items():
            self.assertEqual(info[key], worker.io.sha(path))
        self.assertEqual(info["scoreSources"], [p[1] for p in PATHS[7:]])
        self.assertEqual(info["arms"], [p[0] for p in PATHS])
        self.assertEqual(info["policies"], [PATHS[j][3] for j in ISOLATED])
        self.assertEqual(info["isolated"], list(ISOLATED))
        self.assertEqual(info["vectorArms"], list(VECTORS))
        self.assertEqual(info["layer"], 42)
        digest = worker.io.sha(manifest)
        raw = worker.io.load(manifest, digest)
        isolated = (self.single[1][:, 0] + 1).reshape(8, 8).numpy()
        for name, value in (
            ("order", order),
            ("lengths", (self.full[1][:, 0] + 1).reshape(8, 8).numpy()),
            ("isolatedLengths", isolated),
            (
                "position",
                np.full(
                    (8, 8),
                    len(
                        "Answer Yes or No.\nRecord A: A00\nRecord B: long-B00\nUse only record "
                    )
                    + 1,
                    np.int64,
                ),
            ),
        ):
            np.testing.assert_array_equal(raw[name], value, strict=True)
        np.testing.assert_array_equal(
            raw["spans"][..., 1], self.full[1][:, 1:].reshape(8, 8, 2).numpy()
        )
        for field, value in (("ns", 11), ("baseline", 1024), ("peak", 3072)):
            np.testing.assert_array_equal(
                raw[field], np.full((24, 8), value, np.int64), strict=True
            )
        for name, shape in (
            ("scores", (24, 8, 4, 2)),
            ("diag", (8, 8, 8, 6)),
            ("vectors", (8, 8, 8, 3072)),
        ):
            self.assertEqual(raw[name].shape, shape)
            self.assertEqual(raw[name].dtype, np.float32)
        for j, b in np.ndindex(24, 8):
            with (
                self.subTest(arm=j, batch=b),
                np.load(self.out / f"batch-{b}-{j}.npz", allow_pickle=False) as record,
            ):
                keys = {"scores", "ns", "peak", "baseline"}
                np.testing.assert_allclose(
                    raw["scores"][j, b].ravel(),
                    expected_scores(b, j),
                    atol=1e-6,
                    rtol=1e-6,
                )
                np.testing.assert_array_equal(
                    record["scores"], raw["scores"][j, b], strict=True
                )
                if j in ISOLATED:
                    keys.add("isolatedLengths")
                    np.testing.assert_array_equal(
                        record["isolatedLengths"], isolated[b], strict=True
                    )
                if j in VECTORS:
                    keys.update(("diag", "vectors"))
                    vec = (
                        np.arange(8 * 3072, dtype=np.float32).reshape(8, 3072)
                        + 100 * b
                        + j
                    )
                    diag = np.arange(48, dtype=np.float32).reshape(8, 6) + 100 * b + j
                    diag[:, 1] = GATES
                    for k, val in (("diag", diag), ("vectors", vec)):
                        np.testing.assert_array_equal(
                            raw[k][VECTORS.index(j), b], val, strict=True
                        )
                        np.testing.assert_array_equal(record[k], val, strict=True)
                self.assertEqual(set(record.files), keys)
        with archive.open("ab") as f:
            f.write(b"changed")
        with self.assertRaises(ValueError):
            worker.io.load(manifest, digest)

    def test_preflight_rejects_invalid_inputs_before_loading(self):
        for path in self.files.values():
            original = path.read_bytes()
            path.write_bytes(original + b"x")
            with self.assertRaises(ValueError):
                worker.main(self.root, self.out)
            path.write_bytes(original)
        self.verify.side_effect = ValueError("ambiguous")
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            worker.main(self.root, self.out)
        with (
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}),
            self.assertRaises(RuntimeError),
        ):
            worker.main(self.root, self.out)
        (self.out / "existing").touch()
        with self.assertRaises(RuntimeError):
            worker.main(self.root, self.out)
        self.load.assert_not_called()

    def test_nonfinite_vector_rejects_archive(self):
        def invalid(*args):
            y, v, d = self.predict("agree", *args)
            v[2, 1] = float("nan")
            return y, v, d

        self.net.agree = invalid
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            worker.main(self.root, self.out)
        self.assertFalse((self.out / "isolate.json").exists())
        self.assertFalse((self.out / "isolate.npz").exists())

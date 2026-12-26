"""Inline worker, synthetic paired margins and independent archive checks."""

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
    import rtm_repair_memodaydory_agree_run as worker


# Independent arm contract: name, original score/parameter source, intervention.
PATHS = (
    ("base", 0, None),
    ("ridge_directX", 1, None),
    ("ridge_directZ", 2, None),
    ("ridge_strongX", 3, None),
    ("ridge_rtm", 4, None),
    ("bounded_directX", 5, None),
    ("boundedDrop_rtm", 6, None),
    ("gated42", 0, "gated"),
    ("memorySigned", 6, "signed"),
    ("plainSigned", 0, "signed"),
    ("memoryGated", 6, "gated"),
    ("memoryReverse", 6, "reverse"),
    ("memoryReadout", 6, "signed"),
    ("pairedBase", 0, None),
    ("scalarBase", 0, "scalar"),
    ("scalarBoundX", 5, "scalarX"),
    ("scalarMemory", 6, "scalar"),
    ("scalarZ", 2, "scalarZ"),
    ("pairedZ", 2, None),
    ("pairedX", 1, None),
)
VECTORS = tuple(i for i, row in enumerate(PATHS) if row[2] is not None)
COEFFICIENTS = np.repeat(np.array([-0.75, 0.5, 0, 0.25], np.float32), 2)


def margins(b, j):
    return np.array([1, -3, -2, 1, 0, 2, 4, 4], np.float32) + 2 * j + b / 8


def expected_scores(b, j):
    source = PATHS[j][1]
    if j < 13:
        return margins(b, j)
    pairs = margins(b, source).reshape(4, 2).astype(np.float64)
    gap = pairs[:, 0] - pairs[:, 1]
    if j in (13, 18, 19):
        gate = abs(gap) / (abs(gap) + np.log(3))
    else:
        gate = COEFFICIENTS[::2]
    move = gate * gap / 2
    return (pairs + np.column_stack((move, -move))).ravel()


@unittest.skipIf(torch is None, "requires torch")
class AgreeRun(unittest.TestCase):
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
        # Restore only this module. Clearing the entire import cache can unload
        # lazy PyTorch imports without unregistering their native operators.
        if "tokenizers" in sys.modules:
            self.addCleanup(
                sys.modules.__setitem__, "tokenizers", sys.modules["tokenizers"]
            )
        else:
            self.addCleanup(sys.modules.pop, "tokenizers", None)
        sys.modules["tokenizers"] = SimpleNamespace(Tokenizer=factory)
        self.text = np.array([[f"q{i}", f"left{i}", f"right{i}"] for i in range(32)])
        self.files = {}
        for key, values in (
            ("questions", {"text": self.text}),
            ("weights", {"prior": [1]}),
            ("frozen", {"bound": [2]}),
        ):
            path = self.root / f"{key}.npz"
            np.savez(path, **values)
            self.files[key] = path
            self.enterContext(patch.object(worker, key.upper(), worker.io.sha(path)))
        self.tokens = torch.zeros(8, 8, 20, dtype=torch.long)
        self.marks = torch.zeros(8, 8, 3, dtype=torch.long)
        self.spans = torch.zeros(8, 8, 2, 2, dtype=torch.long)
        self.pos = np.empty((8, 8), np.int64)
        for b, i in np.ndindex(8, 8):
            p = self.pos[b, i] = 10 + (b + i // 2) % 5
            self.tokens[b, i, : p + 4] = b + 1
            self.tokens[b, i, p] = 20 + i % 2
            pair = torch.tensor([[1, 3], [5, p - 3]])
            self.spans[b, i] = pair.flip(0) if i % 2 else pair
            self.marks[b, i, 0] = p + 3
            self.marks[b, i, 1:] = self.spans[b, i, :, 1]
        self.pack = self.enterContext(
            patch.object(worker, "pack", return_value=(self.tokens, self.marks))
        )
        self.enterContext(patch.object(worker, "check_choice", return_value=self.pos))
        self.locate = self.enterContext(
            patch.object(worker, "locate", return_value=self.spans.reshape(64, 2, 2))
        )
        self.params = [None] + [object() for _ in range(6)]

        def coefficients(data, key, indices):
            self.assertEqual(data.files, [key])
            return {PATHS[i][0]: self.params[i] for i in indices}

        self.enterContext(
            patch.object(
                worker,
                "prior_params",
                side_effect=lambda f: coefficients(f, "prior", range(5)),
            )
        )
        self.enterContext(
            patch.object(
                worker,
                "bw_params",
                side_effect=lambda f: coefficients(f, "bound", (5, 6)),
            )
        )
        self.calls = []
        self.net = SimpleNamespace(agree=self.agree)
        self.load = self.enterContext(
            patch.object(worker.Agree, "load", return_value=self.net)
        )
        self.enterContext(
            patch.object(worker, "prior_apply", side_effect=self.prior_apply)
        )
        self.enterContext(
            patch.object(worker, "bound_apply", side_effect=self.bound_apply)
        )

    def batch(self, tokens, marks):
        b = int(tokens[0, 0]) - 1
        self.assertTrue(torch.equal(tokens, self.tokens[b]))
        self.assertTrue(torch.equal(marks, self.marks[b]))
        return b

    def plain(self, net, tokens, marks, name, params, indices):
        self.assertIs(net, self.net)
        source = self.params.index(params)
        self.assertIn(source, indices)
        self.assertEqual(PATHS[source][0], name)
        b = self.batch(tokens, marks)
        self.calls.append((b, source))
        return torch.from_numpy(margins(b, source))

    def prior_apply(self, *args):
        return self.plain(*args, range(5))

    def bound_apply(self, *args):
        return self.plain(*args, (5, 6)), None

    def agree(self, tokens, marks, policy, params, readout):
        b = self.batch(tokens, marks)
        source = self.params.index(params)
        # For policy "signed", only the memory readout defers the write.
        (j,) = [
            i for i in VECTORS if (source, policy, readout) == (*PATHS[i][1:], i == 12)
        ]
        self.calls.append((b, j))
        # Distinct sentinels expose transposed vector, diagnostic and batch slots.
        offset = 100 * b + j
        vector = torch.arange(8 * 3072, dtype=torch.float32).reshape(8, 3072) + offset
        diag = torch.arange(48, dtype=torch.float32).reshape(8, 6) + offset
        diag[:, 1] = torch.from_numpy(COEFFICIENTS)
        return torch.from_numpy(margins(b, source if j >= 14 else j)), vector, diag

    def test_preflight_only(self):
        worker.main(self.root, self.out, True)
        tok, text, tokens, marks = self.locate.call_args.args
        self.assertIs(tok, self.tokenizer)
        np.testing.assert_array_equal(text, self.text)
        torch.testing.assert_close(tokens, self.tokens.reshape(64, -1))
        torch.testing.assert_close(marks, self.marks.reshape(64, 3))
        self.load.assert_not_called()
        self.assertFalse(self.calls)
        self.assertFalse(any(self.out.iterdir()))

    def test_all_paths_and_archive(self):
        worker.main(self.root, self.out)
        self.load.assert_called_once_with(self.root, chunk=2)
        rng = np.random.default_rng(978302)
        order = np.stack([rng.permutation(20) for _ in range(8)])
        expected = [(0, 0)] + [
            (b, j if j in VECTORS else PATHS[j][1])
            for b, perm in enumerate(order)
            for j in perm
        ]
        self.assertEqual(self.calls, expected)
        self.assertTrue((self.out / "warm.npz").is_file())
        self.assertEqual(len(list(self.out.glob("batch-*.npz"))), 160)
        self.assertEqual(worker.DIRECT, (1, 2, 3, 5, 13, 14, 15, 17, 18, 19))
        manifest = self.out / "agree.json"
        archive = self.out / "agree.npz"
        metadata = {
            "registration": worker.REG,
            "checkpoint": worker.REV,
            **{name: worker.io.sha(path) for name, path in self.files.items()},
            "arms": [row[0] for row in PATHS],
            "backend": "cpu",
            "threads": 6,
            "loops": 1,
            "chunk": 2,
            "order_seed": 978302,
            "layer": 42,
            "policies": [PATHS[j][2] for j in VECTORS],
            "diag": ["probe", "gate", "cap", "length", "written", "fraction"],
            "vectorArms": list(VECTORS),
            "scoreSources": [row[1] for row in PATHS[7:]],
            "torch": str(torch.__version__),
            "raw": worker.io.sha(archive),
        }
        self.assertEqual(json.loads(manifest.read_text()), metadata)
        digest = worker.io.sha(manifest)
        raw = worker.io.load(manifest, digest)
        for field, expected in (
            ("order", order),
            ("position", self.pos),
            ("lengths", self.pos + 4),
            ("spans", self.spans.numpy()),
        ):
            np.testing.assert_array_equal(raw[field], expected, strict=True)
        for field, value in (("ns", 11), ("baseline", 1024), ("peak", 3072)):
            np.testing.assert_array_equal(
                raw[field], np.full((20, 8), value, np.int64), strict=True
            )
        for field, shape in (
            ("scores", (20, 8, 4, 2)),
            ("vectors", (10, 8, 8, 3072)),
            ("diag", (10, 8, 8, 6)),
        ):
            self.assertEqual(raw[field].shape, shape)
            self.assertEqual(raw[field].dtype, np.float32)
        for j, b in np.ndindex(20, 8):
            with (
                self.subTest(arm=j, batch=b),
                np.load(self.out / f"batch-{b}-{j}.npz", allow_pickle=False) as record,
            ):
                scores = raw["scores"][j, b]
                np.testing.assert_allclose(
                    scores.ravel(), expected_scores(b, j), rtol=1e-6, atol=1e-6
                )
                np.testing.assert_array_equal(record["scores"], scores, strict=True)
                extras = {"diag", "vectors"} if j in VECTORS else set()
                self.assertEqual(
                    set(record.files), {"baseline", "peak", "ns", "scores"} | extras
                )
                if extras:
                    vec = (
                        np.arange(8 * 3072, dtype=np.float32).reshape(8, -1)
                        + 100 * b
                        + j
                    )
                    diag = np.arange(48, dtype=np.float32).reshape(8, 6) + 100 * b + j
                    diag[:, 1] = COEFFICIENTS
                    for field, target in (("vectors", vec), ("diag", diag)):
                        np.testing.assert_array_equal(
                            record[field], target, strict=True
                        )
                        np.testing.assert_array_equal(
                            raw[field][VECTORS.index(j), b], target, strict=True
                        )
        with archive.open("ab") as handle:
            handle.write(b"tampered")
        with self.assertRaises(ValueError):
            worker.io.load(manifest, digest)

    def test_reject_modified_inputs_before_model(self):
        for path in self.files.values():
            original = path.read_bytes()
            path.write_bytes(original + b"x")
            with self.assertRaises(ValueError):
                worker.main(self.root, self.out)
            path.write_bytes(original)
        self.pack.assert_not_called()
        self.locate.side_effect = ValueError("mixed boundaries")
        with self.assertRaisesRegex(ValueError, "mixed boundaries"):
            worker.main(self.root, self.out)
        self.load.assert_not_called()
        self.assertFalse(any(self.out.iterdir()))

    def test_nonfinite_measurement_blocks_archive(self):
        def invalid(*args):
            scores, vec, diag = self.agree(*args)
            if args[-1]:
                vec[0, 0] = float("nan")
            return scores, vec, diag

        self.net.agree = invalid
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            worker.main(self.root, self.out)
        self.assertFalse((self.out / "agree.json").exists())
        self.assertFalse((self.out / "agree.npz").exists())

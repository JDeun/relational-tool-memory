"""Exercise all 22 unit-conversion paths with character tokens and an inline toy reader."""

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
from test_repair_memodaydory_holdback_run import PATHS as HISTORICAL
from test_repair_memodaydory_isolate_run import GATES, Characters, prompts, scores
from test_repair_memodaydory_route_run import Inline

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_unit_run as worker


# The same ordered subset of earlier controls runs before and after conversion.
MAPPING = (0, 14, 15, 8, 12, 24, 25, 27, 28, 20, 29)
PATHS = tuple(
    (prefix + HISTORICAL[j][0], *HISTORICAL[j][1:])
    for prefix in ("raw_", "unit_")
    for j in MAPPING
)
HELD = (5, 6, 7, 8, 16, 17, 18, 19)
VECTORS = (3, 4, 5, 6, 7, 8, 14, 15, 16, 17, 18, 19)
ISOLATED = tuple(j for j in range(22) if j not in (0, 11))
AMPLIFIED = {10: 9, 21: 20}


def expected_scores(batch, path):
    if path not in AMPLIFIED:
        return scores(batch, path)
    original = scores(batch, AMPLIFIED[path]).reshape(4, 2).astype(float)
    gap = original[:, 0] - original[:, 1]
    coeff = abs(gap) / (abs(gap) + np.log(3))
    shift = gap * coeff / 2
    return (original + np.column_stack((shift, -shift))).ravel()


@unittest.skipIf(torch is None, "requires torch")
class UnitRun(unittest.TestCase):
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
        # Expected rewrites are literals, independent of the implementation.
        questions = ("Wait 1 h?", "Ready?", "Wait 0.5 s?", "Finished?")
        rewritten = ("Wait 60 min?", "Ready?", "Wait 500 ms?", "Finished?")

        def records(q):
            return np.array(
                [
                    [
                        q[(i + i // 4) % 4],
                        f"A{i:02} kept 1 h",
                        f"long-B{i:02} kept 0.5 s",
                    ]
                    for i in range(32)
                ]
            )

        self.text = records(questions)
        self.converted = records(rewritten)
        self.numeric = np.array(
            [[True, False, True, False], [False, True, False, True]] * 4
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
        self.full = [prompts(text, False) for text in (self.text, self.converted)]
        self.single = [prompts(text, True) for text in (self.text, self.converted)]
        self.params = [None] + [object() for _ in range(6)]

        def maps(data, kind, paths):
            self.assertEqual(data.files, [kind])
            return {HISTORICAL[j][0]: self.params[j] for j in paths}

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
            isolate=lambda *args: self.predict("isolate", *args),
            holdback=lambda *args: self.predict("holdback", *args),
        )
        self.load = self.enterContext(
            patch.object(worker.Holdback, "load", return_value=self.net)
        )
        self.enterContext(
            patch.object(
                worker,
                "prior_apply",
                side_effect=lambda net, *args: self.predict("prior", *args)[0],
            )
        )
        self.calls = []
        self.events = []
        clock = iter(range(0, 10000, 11))
        original_measure = worker.measure
        original_select = worker.select
        original_retokenize = worker.retokenize

        def retokenize(*args):
            self.events.append("retokenize")
            return original_retokenize(*args)

        self.retokenize = self.enterContext(
            patch.object(worker, "retokenize", side_effect=retokenize)
        )
        self.pack = self.enterContext(patch.object(worker, "pack", wraps=worker.pack))
        self.locate = self.enterContext(
            patch.object(worker, "locate", wraps=worker.locate)
        )

        def tick():
            self.events.append("tick")
            return next(clock)

        def select(tok, marks, spans):
            self.events.append("preflight" if len(tok) == 64 else "select")
            return original_select(tok, marks, spans)

        def measure(net, tokens, marks, spans, j, params, file, tokenizer, questions):
            b = 0 if file.stem == "warm" else int(file.stem.split("-")[1])
            self.assertIs(net, self.net)
            self.assertIs(params, self.params[PATHS[j][1]])
            self.assertEqual(questions, tuple(self.text[4 * b : 4 * b + 4, 0]))
            self.assertEqual(file.stem, "warm" if not self.calls else f"batch-{b}-{j}")
            self.calls.append((b, j))
            original_measure(
                net, tokens, marks, spans, j, params, file, tokenizer, questions
            )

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
        self.assertEqual(name, policy or HISTORICAL[source][0])
        self.assertIs(params, self.params[source])
        self.events.append((b, j))
        ids, loc = (self.single if j in ISOLATED else self.full)[j // 11]
        torch.testing.assert_close(tokens, ids[8 * b : 8 * b + 8])
        torch.testing.assert_close(marks, loc[8 * b : 8 * b + 8])
        y = torch.from_numpy(scores(b, AMPLIFIED.get(j, j)))
        if j not in VECTORS:
            return y, None, None
        vec = torch.arange(8 * 3072, dtype=torch.float32).reshape(8, 3072) + 100 * b + j
        diag = torch.arange(48, dtype=torch.float32).reshape(8, 6) + 100 * b + j
        diag[:, 1] = torch.from_numpy(GATES)
        if kind == "holdback":
            return y, vec, diag, -vec - 1
        return y, vec, diag

    def test_preflight_uses_real_splice_and_verification_without_model(self):
        worker.main(self.root, self.out, True)
        self.assertEqual(self.verify.call_count, 2)
        self.assertEqual(self.pack.call_count, 2)
        self.assertEqual(self.locate.call_count, 2)
        self.assertEqual(self.select.call_count, 2)
        self.assertEqual(self.retokenize.call_count, 8)
        for call, text in zip(
            self.pack.call_args_list, (self.text, self.converted), strict=True
        ):
            np.testing.assert_array_equal(call.args[1], text)
        self.load.assert_not_called()
        self.assertFalse(any(self.out.iterdir()))

    def test_dispatch_and_archived_measurements(self):
        worker.main(self.root, self.out)
        self.load.assert_called_once_with(self.root, chunk=2)
        self.assertEqual(self.verify.call_count, 2)
        rng = np.random.default_rng(979202)
        order = np.stack([rng.permutation(22) for _ in range(8)])
        expected = [(0, 0)] + [(b, int(j)) for b, row in enumerate(order) for j in row]
        self.assertEqual(self.calls, expected)
        events = []
        for b, j in expected:
            events.append("tick")
            if j >= 11:
                events.append("retokenize")
            if j in ISOLATED:
                events.append("select")
            events.extend([(b, j), "tick"])
        self.assertEqual(self.events[self.events.index("tick") :], events)
        self.assertTrue((self.out / "warm.npz").is_file())
        self.assertEqual(len(list(self.out.glob("batch-*.npz"))), 176)
        self.assertEqual(worker.DIRECT, (1, 7, 8, 9, 10, 11, 12, 18, 19, 20, 21))
        manifest = self.out / "unit.json"
        archive = self.out / "unit.npz"
        info = json.loads(manifest.read_text())
        self.assertEqual(info["raw"], worker.io.sha(archive))
        for key, path in self.files.items():
            self.assertEqual(info[key], worker.io.sha(path))
        self.assertEqual(info["scoreSources"], [p[1] for p in PATHS])
        self.assertEqual(info["arms"], [p[0] for p in PATHS])
        self.assertEqual(info["policies"], [PATHS[j][3] for j in ISOLATED])
        self.assertEqual(info["isolated"], list(ISOLATED))
        self.assertEqual(info["vectorArms"], list(VECTORS))
        self.assertEqual(info["heldArms"], list(HELD))
        self.assertEqual(
            info["diag"], ["probe", "gate", "cap", "length", "written", "fraction"]
        )
        self.assertEqual(info["order_seed"], 979202)
        self.assertEqual(info["layer"], 42)
        self.assertEqual(info["applyAfter"], 50)
        self.assertEqual(info["loops"], 1)
        self.assertEqual(info["chunk"], 2)
        self.assertEqual(info["threads"], 6)
        self.assertEqual(info["backend"], "cpu")
        digest = worker.io.sha(manifest)
        raw = worker.io.load(manifest, digest)

        def lengths(paths):
            return np.stack(
                [(marks[:, 0] + 1).reshape(8, 8).numpy() for _, marks in paths]
            )

        isolated = lengths(self.single)
        full = lengths(self.full)
        # Both representations share the same two bodies and selection offset.
        prefix = "Answer Yes or No.\nRecord A: A00 kept 1 h\nRecord B: long-B00 kept 0.5 s\nUse only record "
        ends = self.full[0][1][:, 1:].reshape(8, 8, 2).numpy()
        widths = np.tile(
            [
                [len(self.text[0, 1]), len(self.text[0, 2])],
                [len(self.text[0, 2]), len(self.text[0, 1])],
            ],
            (8, 4, 1),
        )
        for name, value in (
            ("order", order),
            ("lengths", full),
            ("isolatedLengths", isolated),
            ("numeric", self.numeric),
            ("position", np.full((8, 8), len(prefix) + 1, np.int64)),
            ("spans", np.stack([ends - widths + 1, ends], axis=-1)),
        ):
            np.testing.assert_array_equal(raw[name], value, strict=True)
        for field, value in (("ns", 11), ("baseline", 1024), ("peak", 3072)):
            np.testing.assert_array_equal(
                raw[field], np.full((22, 8), value, np.int64), strict=True
            )
        for name, shape in (
            ("scores", (22, 8, 4, 2)),
            ("diag", (12, 8, 8, 6)),
            ("vectors", (12, 8, 8, 3072)),
            ("h42", (8, 8, 8, 3072)),
        ):
            self.assertEqual(raw[name].shape, shape)
            self.assertEqual(raw[name].dtype, np.float32)
        for j, b in np.ndindex(22, 8):
            with (
                self.subTest(arm=j, batch=b),
                np.load(self.out / f"batch-{b}-{j}.npz", allow_pickle=False) as record,
            ):
                keys = {"scores", "ns", "peak", "baseline", "lengths"}
                np.testing.assert_array_equal(
                    record["lengths"], full[j // 11, b], strict=True
                )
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
                        record["isolatedLengths"], isolated[j // 11, b], strict=True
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
                    if j in HELD:
                        keys.add("h42")
                        target = -vec - 1
                        np.testing.assert_array_equal(
                            raw["h42"][HELD.index(j), b], target, strict=True
                        )
                        np.testing.assert_array_equal(
                            record["h42"], target, strict=True
                        )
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
            y, v, d = self.predict("isolate", *args)
            if v is not None:
                v[2, 1] = float("nan")
            return y, v, d

        self.net.isolate = invalid
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            worker.main(self.root, self.out)
        self.assertFalse((self.out / "unit.json").exists())
        self.assertFalse((self.out / "unit.npz").exists())

    def test_nonfinite_h42_rejects_archive(self):
        def invalid(*args):
            scores, vec, diag, h42 = self.predict("holdback", *args)
            h42[7, -1] = float("inf")
            return scores, vec, diag, h42

        self.net.holdback = invalid
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            worker.main(self.root, self.out)
        self.assertFalse((self.out / "unit.json").exists())
        self.assertFalse((self.out / "unit.npz").exists())

    def test_reject_changed_suffix_at_preflight(self):
        original = self.retokenize.side_effect

        def alter(*args):
            tokens, marks = original(*args)
            tokens[0, marks[0, 0]] += 1
            return tokens, marks

        self.retokenize.side_effect = alter
        with self.assertRaises(ValueError):
            worker.main(self.root, self.out, True)
        self.retokenize.assert_called()
        self.load.assert_not_called()
        self.assertFalse(any(self.out.iterdir()))

    def test_reject_imbalanced_synthetic_panel(self):
        text = self.text.copy()
        text[0, 0] = "Ready?"
        np.savez(self.files["questions"], text=text)
        with (
            patch.object(worker, "QUESTIONS", worker.io.sha(self.files["questions"])),
            self.assertRaises(ValueError),
        ):
            worker.main(self.root, self.out, True)
        self.load.assert_not_called()
        self.assertFalse(any(self.out.iterdir()))

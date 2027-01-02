"""Audit paired formula dispatch with a character tokenizer and an inline reader."""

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
from test_repair_memodaydory_equal_run import PATHS as ORIGINAL
from test_repair_memodaydory_isolate_run import GATES, Characters, prompts
from test_repair_memodaydory_route_run import Inline

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_formula_run as worker


BLOCK = (2, 3, 4, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18)
PRIOR = (0, 1, *BLOCK, *BLOCK)
PATHS = tuple(
    (("formula_" if j >= 15 else "") + ORIGINAL[i][0], *ORIGINAL[i][1:])
    for j, i in enumerate(PRIOR)
)
HELD = (5, 6, 8, 9, 10, 11, 12, 13, 18, 19, 21, 22, 23, 24, 25, 26)
VECTORS = tuple(sorted((4, 17, *HELD)))
MATCHED = (*range(8, 15), *range(21, 28))


def panel():
    # Expected unit substitutions and expression strings are literal fixtures.
    pairs = [
        (
            "Wait more than 1 h?",
            "Wait more than 60 min?",
            "left 45 min",
            "right 45 min",
            ("45 > 60?", "45 > 60?"),
        ),
        ("Done?", "Done?", "left open", "right shut", ("", "")),
        (
            "0.5 s 미만인가요?",
            "500 ms 미만인가요?",
            "left 500 ms",
            "right 42 ms",
            ("500 < 500?", "42 < 500?"),
        ),
        ("Full?", "Full?", "left full", "right full", ("", "")),
        (
            "Wait more than 1 h?",
            "Wait more than 60 min?",
            "left 45 min",
            "right 75 min",
            ("45 > 60?", "75 > 60?"),
        ),
    ]
    order = (np.arange(4) + np.arange(8)[:, None]) % 4
    order[4:] = np.where(order[4:] == 0, 4, order[4:])

    def text(condition):
        return np.array(
            [
                (pairs[i][condition], chr(65 + b) + pairs[i][2], pairs[i][3])
                for b, row in enumerate(order)
                for i in row
            ]
        )

    normalized = text(1)
    rows = []
    for index, (question, left, right) in zip(order.ravel(), normalized, strict=True):
        for report, expression in zip((left, right), pairs[index][4], strict=True):
            q = question + ("\n" + expression if expression else "")
            rows.append((q, report, report))
    # One independent single-record prompt for each side of every pair.
    augmented = tuple(x[::2] for x in prompts(rows, True))
    return text(0), normalized, augmented, order == 0, order % 2 == 0


def trial_scores(b, j):
    # Mean controls start with their corresponding tailBound outputs.
    source = {14: 6, 27: 19}.get(j, j)
    values = np.array([2, -4, -3, 5, 2, 0, 3, 7], np.float32)
    return values.reshape(4, 2) + b / 8 + source / 4


def traces(b, j, shared):
    # Distinct values in every recorded row and column reveal swapped axes.
    held = np.arange(8 * 3072, dtype=np.float32).reshape(8, 3072) + 100 * b + j
    diag = np.arange(48, dtype=np.float32).reshape(8, 6) + 100 * b + j
    diag[:, 1] = GATES
    if j in MATCHED:
        diag[np.repeat(shared, 2), 1] = -1
    vector = (held + 1) * diag[:, 1:2]
    return vector, diag, held


@unittest.skipIf(torch is None, "requires torch")
class FormulaRun(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.out = self.root / "out"
        self.out.mkdir()
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}))
        if "tokenizers" in sys.modules:
            self.addCleanup(
                sys.modules.__setitem__, "tokenizers", sys.modules["tokenizers"]
            )
        else:
            self.addCleanup(sys.modules.pop, "tokenizers", None)
        sys.modules["tokenizers"] = SimpleNamespace(Tokenizer=Characters)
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
        self.text, self.normalized, self.augmented, self.shared, self.numeric = panel()
        self.full = [prompts(t, False) for t in (self.text, self.normalized)]
        self.single = [prompts(t, True) for t in (self.text, self.normalized)]
        self.install("questions", text=self.text)
        self.install("weights", prior=[1])
        self.install("frozen", bound=[2])
        self.params = {j: object() for j in (0, 5, 6)}
        self.enterContext(
            patch.object(worker, "prior_params", return_value={"base": self.params[0]})
        )
        self.enterContext(
            patch.object(
                worker,
                "bw_params",
                return_value={
                    "bounded_directX": self.params[5],
                    "boundedDrop_rtm": self.params[6],
                },
            )
        )
        # Use a fixed synthetic dispatch order, independent of any trial allocation.
        self.order = np.stack(
            [np.roll(np.arange(28, dtype=np.int64), i + 1) for i in range(8)]
        )
        self.enterContext(
            patch.object(worker, "schedule", return_value=self.order.copy())
        )
        self.calls = []
        self.events = []
        self.net = SimpleNamespace(
            isolate=lambda *a: self.predict("isolate", *a),
            holdback=lambda *a: self.predict("holdback", *a),
            equal=lambda *a: self.predict("equal", *a),
        )
        self.load = self.enterContext(
            patch.object(worker.Equal, "load", return_value=self.net)
        )
        self.enterContext(
            patch.object(
                worker,
                "prior_apply",
                side_effect=lambda net, *a: self.predict("prior", *a)[0],
            )
        )
        original = worker.measure

        def measure(net, tok, marks, spans, j, params, file, tokenizer, records):
            b = 0 if not self.calls else int(file.stem.split("-")[1])
            self.assertEqual(file.stem, f"batch-{b}-{j}" if self.calls else "warm")
            self.assertIs(net, self.net)
            self.assertIs(params, self.params[PATHS[j][1]])
            np.testing.assert_array_equal(records, self.text[b * 4 : b * 4 + 4])
            self.calls.append((b, j))
            original(net, tok, marks, spans, j, params, file, tokenizer, records)

        self.enterContext(patch.object(worker, "measure", side_effect=measure))
        clock = iter(range(0, 20000, 17))

        def tick():
            self.events.append("tick")
            return next(clock)

        self.enterContext(patch.object(worker, "perf_counter_ns", side_effect=tick))
        for target, name in (
            (worker.equal, "match"),
            (worker, "retokenize"),
            (worker, "select"),
            (worker.formula, "augment"),
            (worker.equal, "average"),
        ):
            current = getattr(target, name)

            def trace(*args, fn=current, key=name):
                self.events.append(key)
                return fn(*args)

            self.enterContext(patch.object(target, name, side_effect=trace))

    def install(self, name, **fields):
        file = self.root / (name + ".npz")
        np.savez(file, **fields)
        self.enterContext(patch.object(worker, name.upper(), worker.io.sha(file)))

    def predict(self, kind, tokens, marks, policy, params, shared=None):
        b, j = self.calls[-1]
        _, source, method, expected_policy = PATHS[j]
        self.assertEqual(kind, method)
        self.assertEqual(policy, expected_policy or "base")
        self.assertIs(params, self.params[source])
        self.events.append((b, j))
        if j >= 15:
            ids, loc = self.augmented
        else:
            ids, loc = (self.full if j < 2 else self.single)[int(j > 0)]
        torch.testing.assert_close(tokens, ids[8 * b : 8 * b + 8])
        torch.testing.assert_close(marks, loc[8 * b : 8 * b + 8])
        if kind == "equal":
            torch.testing.assert_close(shared, torch.from_numpy(self.shared[b]))
        else:
            self.assertIsNone(shared)
        scores = torch.from_numpy(trial_scores(b, j).ravel())
        vec, diag, held = map(torch.from_numpy, traces(b, j, self.shared[b]))
        if kind in ("equal", "holdback"):
            return scores, vec, diag, held
        return scores, vec, diag

    def test_dispatch_warmup_and_measured_regions(self):
        worker.main(self.root, self.out)
        self.load.assert_called_once_with(self.root, chunk=2)
        expected = [
            (0, 0),
            *((b, j) for b, row in enumerate(self.order.tolist()) for j in row),
        ]
        self.assertEqual(self.calls, expected)
        events = []
        for b, j in expected:
            events.append("tick")
            if j:
                events.append("retokenize")
            if j in MATCHED:
                events.append("match")
            if j >= 2:
                events.append("select")
            if j >= 15:
                events.append("augment")
            events.append((b, j))
            if j in (14, 27):
                events.append("average")
            events.append("tick")
        self.assertEqual(self.events[self.events.index("tick") :], events)
        with np.load(self.out / "warm.npz", allow_pickle=False) as warm:
            np.testing.assert_array_equal(warm["scores"], trial_scores(0, 0))
        self.assertEqual(len(list(self.out.glob("batch-*.npz"))), 224)
        self.assertEqual(
            worker.DIRECT, (1, 2, 5, 6, 7, 12, 13, 14, 15, 18, 19, 20, 25, 26, 27)
        )
        manifest = self.out / "formula.json"
        info = json.loads(manifest.read_text())
        self.assertEqual(info["scoreSources"], [p[1] for p in PATHS])
        self.assertEqual(info["arms"], [p[0] for p in PATHS])
        self.assertEqual(info["heldArms"], list(HELD))
        self.assertEqual(info["vectorArms"], list(VECTORS))
        self.assertEqual(info["matchingArms"], list(MATCHED))
        self.assertEqual(info["priorArms"], list(PRIOR))
        self.assertEqual(info["formulaArms"], list(range(15, 28)))
        for key in ("scoreSources", "priorArms"):
            self.assertEqual(info[key][2:15], info[key][15:28])
        self.assertEqual(info["policies"][:13], info["policies"][13:])
        self.assertEqual(
            info["policies"],
            ([p[3] for p in PATHS[2:14]] + ["tailBoundMean"]) * 2,
        )
        self.assertEqual(
            info["diag"],
            ["probe", "signedGate", "cap", "length", "written", "fraction"],
        )
        self.assertEqual((info["layer"], info["lateAfter"]), (42, 50))
        self.assertEqual(info["raw"], worker.io.sha(self.out / "formula.npz"))
        raw = worker.io.load(manifest, worker.io.sha(manifest))
        self.assertEqual(raw["scores"].shape, (28, 8, 4, 2))
        self.assertEqual(raw["vectors"].shape, (18, 8, 8, 3072))
        self.assertEqual(raw["diag"].shape, (18, 8, 8, 6))
        self.assertEqual(raw["h42"].shape, (16, 8, 8, 3072))
        for key, truth in (
            ("shared", self.shared),
            ("numeric", self.numeric),
            ("order", self.order),
        ):
            np.testing.assert_array_equal(raw[key], truth, strict=True)
        for key, number in (("ns", 17), ("baseline", 1024), ("peak", 3072)):
            np.testing.assert_array_equal(
                raw[key], np.full((28, 8), number, np.int64), strict=True
            )
        for key, paths in (("lengths", self.full), ("isolatedLengths", self.single)):
            sizes = np.stack(
                [(loc[:, 0].numpy() + 1).reshape(8, 8) for _, loc in paths]
            )
            np.testing.assert_array_equal(raw[key], sizes, strict=True)
        sizes = (self.augmented[1][:, 0] + 1).reshape(8, 8).numpy()
        np.testing.assert_array_equal(raw["formulaLengths"], sizes, strict=True)
        delta = sizes - raw["isolatedLengths"][1]
        mask = np.repeat(self.numeric, 2, axis=1)
        self.assertTrue((delta[mask] > 0).all())
        self.assertTrue((delta[~mask] == 0).all())
        for j, b in np.ndindex(28, 8):
            with (
                self.subTest(arm=j, batch=b),
                np.load(self.out / f"batch-{b}-{j}.npz", allow_pickle=False) as record,
            ):
                self.check_record(record, raw, b, j)

    def check_record(self, record, raw, b, j):
        keys = {"scores", "ns", "peak", "baseline", "lengths"}
        np.testing.assert_array_equal(record["lengths"], raw["lengths"][int(j > 0), b])
        if j >= 2:
            keys.add("isolatedLengths")
            np.testing.assert_array_equal(
                record["isolatedLengths"],
                raw["formulaLengths"][b] if j >= 15 else raw["isolatedLengths"][1, b],
            )
        if j in MATCHED:
            keys.add("shared")
            np.testing.assert_array_equal(record["shared"], self.shared[b], strict=True)
        expected = trial_scores(b, j)
        if j in (14, 27):
            pair = self.shared[b]
            before = raw["scores"][j - 8, b]
            expected[pair] = before[pair].mean(axis=1, keepdims=True)
            np.testing.assert_array_equal(raw["scores"][j, b, ~pair], before[~pair])
        np.testing.assert_allclose(raw["scores"][j, b], expected, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(
            record["scores"], raw["scores"][j, b], strict=True
        )
        vec, diag, held = traces(b, j, self.shared[b])
        for key, arms, truth in (
            ("diag", VECTORS, diag),
            ("vectors", VECTORS, vec),
            ("h42", HELD, held),
        ):
            if j in arms:
                keys.add(key)
                np.testing.assert_array_equal(
                    raw[key][arms.index(j), b], truth, strict=True
                )
                np.testing.assert_array_equal(record[key], truth, strict=True)
        self.assertEqual(set(record.files), keys)

    def test_preflight_numeric_shared_and_mismatch(self):
        worker.main(self.root, self.out, True)
        self.assertEqual(self.numeric.sum(), 16)
        self.assertEqual(self.shared.sum(), 4)
        for i in (0, 2):
            changed = self.text.copy()
            changed[i, 2] = changed[i, 1] if i == 2 else "other 33 min"
            self.install("questions", text=changed)
            with self.assertRaises(ValueError):
                worker.main(self.root, self.out, True)
        self.load.assert_not_called()
        self.assertFalse(any(self.out.iterdir()))

    def test_token_identity_without_numeric_and_formula_endpoints(self):
        base, points = self.single[1]
        ids, shifted = self.augmented
        torch.testing.assert_close(points[:, 1:], shifted[:, 1:])
        for b in range(8):
            records = [tuple(row) for row in self.text[4 * b : 4 * b + 4].tolist()]
            batch = slice(8 * b, 8 * b + 8)
            actual, marks = worker.formula.augment(
                Characters(), records, base[batch], points[batch]
            )
            torch.testing.assert_close(actual, ids[batch])
            torch.testing.assert_close(marks, shifted[batch])
            for row in range(8):
                i = 8 * b + row
                if self.numeric[b, row // 2]:
                    stop = int(points[i, 1]) + 1
                else:
                    stop = int(points[i, 0]) + 1
                    self.assertEqual(int(marks[row, 0]) + 1, stop)
                torch.testing.assert_close(actual[row, :stop], base[i, :stop])

    def test_preflight_refuses_wrong_expression_and_changed_nonnumeric_tail(self):
        original = worker.formula.augment.side_effect
        for row in (0, 2):

            def alter(*args, i=row):
                ids, marks = original(*args)
                ids[i, marks[i, 0] - 9] += 1
                return ids, marks

            worker.formula.augment.side_effect = alter
            with self.subTest(row=row), self.assertRaises(ValueError):
                worker.main(self.root, self.out, True)
        self.load.assert_not_called()
        self.assertFalse(any(self.out.iterdir()))

    def test_changed_membership_during_measurement_fails(self):
        original = worker.equal.match.side_effect

        def alter(records):
            flags = original(records)
            return ~flags if self.calls else flags

        worker.equal.match.side_effect = alter
        with self.assertRaisesRegex(ValueError, "membership"):
            worker.main(self.root, self.out)
        self.assertFalse((self.out / "formula.json").exists())

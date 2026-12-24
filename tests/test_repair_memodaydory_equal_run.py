"""Exercise 20 paths on synthetic character tokens, including signed write traces."""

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
from test_repair_memodaydory_isolate_run import GATES, Characters, prompts
from test_repair_memodaydory_route_run import Inline
from test_repair_memodaydory_unit_run import PATHS as UNIT

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_equal_run as worker


PATHS = (
    UNIT[0],
    *UNIT[11:],
    ("shared_immediate", 6, "equal", "immediate"),
    ("shared_late", 6, "equal", "late"),
    ("shared_plain", 0, "equal", "plain"),
    ("shared_readout", 6, "equal", "readout"),
    ("shared_tailPlain", 0, "equal", "tailPlain"),
    ("shared_tailBound", 5, "equal", "tailBound"),
    ("shared_directMean", 5, "holdback", "tailBound"),
    ("shared_immediateMean", 6, "isolate", "gated"),
)
HELD = (6, 7, 8, 9, 12, 13, 14, 15, 16, 17)
VECTORS = (4, 5, *HELD)


def panel():
    # Equal reports need not equal the amount requested in the question.
    pairs = [
        ("Wait 1 h?", "Wait 60 min?", "left 45 min", "right 45 min"),
        ("Done?", "Done?", "left open", "right shut"),
        ("Wait 0.5 s?", "Wait 500 ms?", "left 500 ms", "right 520 ms"),
        ("Full?", "Full?", "left full", "right full"),
    ]
    order = (np.arange(4) + np.arange(8)[:, None]) % 4

    def text(condition):
        return np.array(
            [
                (pairs[i][condition], chr(65 + b) + pairs[i][2], pairs[i][3])
                for b, row in enumerate(order)
                for i in row
            ]
        )

    return text(0), text(1), order == 0, order % 2 == 0


def trial_scores(b, j):
    source = {11: 10, 18: 9, 19: 4}.get(j, j)
    values = np.array([2, -4, -3, 5, 2, 0, 3, 7], np.float32)
    return values.reshape(4, 2) + b / 8 + source / 4


def traces(b, j, shared):
    # Distinct values in every recorded row and column reveal swapped axes.
    held = np.arange(8 * 3072, dtype=np.float32).reshape(8, 3072) + 100 * b + j
    diag = np.arange(48, dtype=np.float32).reshape(8, 6) + 100 * b + j
    diag[:, 1] = GATES
    if j >= 12:
        diag[np.repeat(shared, 2), 1] = -1
    vector = (held + 1) * diag[:, 1:2]
    return vector, diag, held


@unittest.skipIf(torch is None, "requires torch")
class EqualRun(unittest.TestCase):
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
        self.text, self.normalized, self.shared, self.numeric = panel()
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
            [np.roll(np.arange(20, dtype=np.int64), i + 1) for i in range(8)]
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
        for name in ("match", "retokenize", "select"):
            current = getattr(worker, name)

            def trace(*args, fn=current, key=name):
                self.events.append(key)
                return fn(*args)

            self.enterContext(patch.object(worker, name, side_effect=trace))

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
            if j >= 12:
                events.append("match")
            if j >= 2:
                events.append("select")
            events.extend([(b, j), "tick"])
        self.assertEqual(self.events[self.events.index("tick") :], events)
        with np.load(self.out / "warm.npz", allow_pickle=False) as warm:
            np.testing.assert_array_equal(warm["scores"], trial_scores(0, 0))
        self.assertEqual(len(list(self.out.glob("batch-*.npz"))), 160)
        self.assertEqual(worker.DIRECT, (1, 2, 8, 9, 10, 11, 16, 17, 18))
        manifest = self.out / "equal.json"
        info = json.loads(manifest.read_text())
        self.assertEqual(info["scoreSources"], [p[1] for p in PATHS])
        self.assertEqual(info["arms"], [p[0] for p in PATHS])
        self.assertEqual(info["heldArms"], list(HELD))
        self.assertEqual(info["vectorArms"], list(VECTORS))
        self.assertEqual(info["matchingArms"], list(range(12, 20)))
        self.assertEqual(
            info["policies"],
            [p[3] for p in PATHS[2:18]] + ["tailBoundMean", "gatedMean"],
        )
        self.assertEqual(
            info["diag"],
            ["probe", "signedGate", "cap", "length", "written", "fraction"],
        )
        self.assertEqual((info["layer"], info["lateAfter"]), (42, 50))
        self.assertEqual(info["raw"], worker.io.sha(self.out / "equal.npz"))
        raw = worker.io.load(manifest, worker.io.sha(manifest))
        self.assertEqual(raw["scores"].shape, (20, 8, 4, 2))
        self.assertEqual(raw["vectors"].shape, (12, 8, 8, 3072))
        self.assertEqual(raw["diag"].shape, (12, 8, 8, 6))
        self.assertEqual(raw["h42"].shape, (10, 8, 8, 3072))
        for key, truth in (
            ("shared", self.shared),
            ("numeric", self.numeric),
            ("order", self.order),
        ):
            np.testing.assert_array_equal(raw[key], truth, strict=True)
        for key, number in (("ns", 17), ("baseline", 1024), ("peak", 3072)):
            np.testing.assert_array_equal(
                raw[key], np.full((20, 8), number, np.int64), strict=True
            )
        for key, paths in (("lengths", self.full), ("isolatedLengths", self.single)):
            sizes = np.stack(
                [(loc[:, 0].numpy() + 1).reshape(8, 8) for _, loc in paths]
            )
            np.testing.assert_array_equal(raw[key], sizes, strict=True)
        for j, b in np.ndindex(20, 8):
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
                record["isolatedLengths"], raw["isolatedLengths"][1, b]
            )
        if j >= 12:
            keys.add("shared")
            np.testing.assert_array_equal(record["shared"], self.shared[b], strict=True)
        expected = trial_scores(b, j)
        if j == 11:
            gap = expected[:, 0] - expected[:, 1]
            shift = 0.5 * gap * abs(gap) / (abs(gap) + np.log(3))
            expected = expected + np.column_stack((shift, -shift))
        elif j in (18, 19):
            pair = self.shared[b]
            expected[pair] = expected[pair].sum() / 2
            before = raw["scores"][9 if j == 18 else 4, b]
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
        self.assertEqual(self.shared.sum(), 8)
        for i in (0, 2):
            changed = self.text.copy()
            changed[i, 2] = changed[i, 1] if i == 2 else "other 33 min"
            self.install("questions", text=changed)
            with self.assertRaises(ValueError):
                worker.main(self.root, self.out, True)
        self.load.assert_not_called()
        self.assertFalse(any(self.out.iterdir()))

    def test_shared_is_pairwise_not_global_or_against_question(self):
        block = [
            ("Q 1 h?", "A 30 min", "B 30 min"),
            ("Q 0.5 s?", "A 500 ms", "B 400 ms"),
            ("Q 2 m?", "A 200 cm", "B 200 cm"),
            ("Ready?", "Ready.", "Ready."),
        ]
        flags = worker.match(block)
        self.assertEqual(flags.tolist(), [True, False, True, False])
        scores = torch.tensor([3.0, 7.0, 1.0, 2.0, 20.0, -30.0, -4.0, 1.0])
        pooled = worker.average(scores, flags)
        self.assertEqual(pooled.tolist(), [5, 5, 1, 2, -5, -5, -4, 1])
        for malformed in ("3 s", "3 min and 4 min", "none", "1.5 min", "0 min"):
            bad = [("Q 1 h?", malformed, "30 min"), *block[1:]]
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                worker.match(bad)

    def test_changed_membership_during_measurement_fails(self):
        original = worker.match.side_effect

        def alter(records):
            flags = original(records)
            return ~flags if self.calls else flags

        worker.match.side_effect = alter
        with self.assertRaisesRegex(ValueError, "membership"):
            worker.main(self.root, self.out)
        self.assertFalse((self.out / "equal.json").exists())

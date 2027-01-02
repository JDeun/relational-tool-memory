"""Blind repeat, parity and CPU input checks with a tiny synthetic reader."""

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
from test_repair_memodaydory_digit_run import digit_examples
from test_repair_memodaydory_isolate_run import Characters
from test_repair_memodaydory_route_run import Inline

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_recall_run as run


class Toy:
    def __init__(self):
        self.c, self.w, self.backend, self.chunk = {}, {}, None, 2
        self.calls = []
        self.probes = 0
        self.corrupt = None

    def recall(self, ids, loc, weight, mode):
        self.calls.append(mode)
        if ids.shape[0] != 8 or loc.shape != (8, 3):
            raise AssertionError("Expected one eight-row batch")
        h = torch.zeros(8, 3072)
        h[:, 0] = torch.arange(8)
        s = h[:, 0] - 3.5
        delta = torch.zeros_like(h)
        if mode == "base":
            if weight is not None:
                raise AssertionError("Unexpected weight")
            raw = gate = torch.zeros(4)
        elif mode == "rule":
            raw = gate = torch.where(weight, -1.0, 0.5)
        else:
            raw = weight[-1].expand(4)
            gate = -raw if mode == "reverse" else raw
        if mode in ("learned", "reverse", "rule"):
            delta[::2, 0] = gate
            delta[1::2, 0] = -gate
            s = s + delta[:, 0]
        adjusted = s
        if mode in ("direct", "directHard"):
            scale = gate.sign() if mode == "directHard" else gate
            adjusted = s + scale.repeat_interleave(2)
        if self.corrupt == len(self.calls):
            h[0, 1] = -0.0
        return adjusted, h, delta, raw, gate, s

    def _probe(self, h42):
        self.probes += 1
        return h42[:, 0]


@unittest.skipIf(torch is None, "requires torch")
class Trial(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.dest = self.root / "out"
        self.dest.mkdir()
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}))
        self.enterContext(
            patch.dict(
                sys.modules, {"tokenizers": SimpleNamespace(Tokenizer=Characters)}
            )
        )
        self.enterContext(patch.object(torch, "set_num_threads"))
        self.enterContext(
            patch.object(
                run.mp, "get_context", return_value=SimpleNamespace(Process=Inline)
            )
        )
        self.enterContext(patch.object(run, "rss", return_value=1024))
        self.enterContext(
            patch.object(
                run.resource, "getrusage", return_value=SimpleNamespace(ru_maxrss=3)
            )
        )
        self.enterContext(patch.object(run.core, "YN", (7, 8)))
        config = self.root / "config.json"
        config.write_text("{}")
        self.enterContext(
            patch.object(run.core, "HASHES", {"config.json": run.io.sha(config)})
        )
        self.q, self.w = self.root / "questions.npz", self.root / "weight.npz"
        np.savez(self.q, text=digit_examples())
        np.savez(self.w, weight=np.full(6146, 0.5, dtype=np.float32))
        self.enterContext(patch.object(run, "QUESTIONS", run.io.sha(self.q)))
        self.enterContext(patch.object(run, "WEIGHT", run.io.sha(self.w)))
        self.lean = Toy()
        self.reference = Toy()
        self.load = self.enterContext(
            patch.object(run.Lean, "load", return_value=self.lean)
        )
        self.compact = self.enterContext(
            patch.object(run, "Recall", return_value=self.reference)
        )

    def test_all_arms_with_exact_repeats(self):
        run.main(self.root, self.dest, True)
        self.load.assert_not_called()
        self.assertFalse(list(self.dest.iterdir()))
        run.main(self.root, self.dest)
        self.assertEqual(len(self.lean.calls), 241)
        self.assertEqual(self.lean.probes, 8)
        self.assertEqual(self.reference.calls, ["base"])
        self.assertIs(self.compact.call_args.args[1], self.lean.w)
        self.assertEqual(len(list(self.dest.glob("batch-*.npz"))), 240)
        for name in ("warm", "reference"):
            with np.load(self.dest / f"{name}.npz", allow_pickle=False) as f:
                self.assertEqual(set(f.files), {"scores", "h42"})
        for r in range(3):
            with np.load(self.dest / f"batch-{r}-0-0.npz", allow_pickle=False) as f:
                if r:
                    self.assertEqual(set(f.files), set(run.TIMING))
                else:
                    self.assertTrue(set(run.CAPTURES).issubset(f.files))
        manifest = self.dest / "recall.json"
        raw = run.io.load(manifest, run.io.sha(manifest))
        meta = json.loads(manifest.read_text())
        self.assertEqual(run.DIRECT, (0, 3, 4, 7, 8))
        self.assertEqual(meta["order_seed"], 980702)
        self.assertEqual(meta["repeats"], 3)
        self.assertEqual(raw["order"].shape, (3, 8, 10))
        np.testing.assert_array_equal(raw["order"], run.schedule())
        np.testing.assert_array_equal(
            np.sort(raw["order"], axis=-1), np.tile(np.arange(10), (3, 8, 1))
        )
        for key in run.TIMING:
            self.assertEqual(raw[key].shape, (3, 10, 8))
            self.assertTrue((raw[key] > 0).all())
        for key, shape in run.CAPTURES.items():
            self.assertEqual(raw[key].shape, (10, 8, *shape))
        np.testing.assert_array_equal(raw["probe"], raw["h42"][0, :, :, 0])
        np.testing.assert_array_equal(raw["scores"][6], raw["scores"][0])
        np.testing.assert_array_equal(raw["delta"][2], -raw["delta"][5])
        np.testing.assert_array_equal(raw["gate"][2], raw["gate"][4])
        self.assertFalse(np.array_equal(raw["scores"][3], raw["scores"][4]))
        grouped = raw["shared"] | raw["near"]
        np.testing.assert_array_equal(raw["gate"][1] == -1, raw["shared"])
        np.testing.assert_array_equal(raw["gate"][9] == -1, grouped)
        s = raw["scores"][0]
        enabled = (raw["signal"] & ~raw["numeric"])[..., None]
        shifted = np.where(enabled, s + np.float32(0.4), s)
        np.testing.assert_array_equal(raw["scores"][7], shifted)
        pooled = np.where(grouped[..., None], shifted.mean(2, keepdims=True), shifted)
        np.testing.assert_array_equal(raw["scores"][8], pooled)
        for j in (3, 4, 7, 8):
            np.testing.assert_array_equal(raw["unadjusted"][j], s)
        with self.assertRaises(RuntimeError):
            run.main(self.root, self.dest)

    def test_reference_rejects_even_sign_bit_change(self):
        self.reference.corrupt = 1
        with self.assertRaisesRegex(ValueError, "Bit mismatch in h42"):
            run.main(self.root, self.dest)
        self.assertEqual(len(self.lean.calls), 1)
        self.assertFalse(list(self.dest.iterdir()))

    def test_repeat_rejected_before_persisting_mismatch(self):
        self.lean.corrupt = 82
        with self.assertRaisesRegex(ValueError, "Bit mismatch in h42"):
            run.main(self.root, self.dest)
        self.assertEqual(len(list(self.dest.glob("batch-*.npz"))), 80)
        self.assertFalse((self.dest / "recall.json").exists())

    def test_input_locks_and_preflight(self):
        with (
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}),
            self.assertRaises(RuntimeError),
        ):
            run.main(self.root, self.dest, True)
        with (
            patch.object(run, "QUESTIONS", "wrong"),
            self.assertRaisesRegex(ValueError, "physical"),
        ):
            run.main(self.root, self.dest, True)
        with (
            patch.object(run, "WEIGHT", "wrong"),
            self.assertRaisesRegex(ValueError, "physical"),
        ):
            run.main(self.root, self.dest, True)
        (self.root / "config.json").write_text("changed")
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            run.main(self.root, self.dest, True)
        np.savez(self.w, weight=np.ones(6146, dtype=np.float64))
        with (
            patch.object(run, "WEIGHT", run.io.sha(self.w)),
            self.assertRaisesRegex(ValueError, "relation vector"),
        ):
            run.main(self.root, self.dest, True)
        self.load.assert_not_called()

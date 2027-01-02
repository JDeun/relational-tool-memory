"""Full blind worker on toy strings only, with a miniature backbone stub."""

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
from test_repair_memodaydory_isolate_run import Characters
from test_repair_memodaydory_route_run import Inline

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_toggle_run as run
    import rtm_repair_memodaydory_toggle_score as score
    from rtm_repair_memodaydory_contrast_model import correction


def examples():
    text = []
    for i in range(8):
        q = "Does the tool take more than 1 h?"
        first = "The task uses 45 min and red."
        second = "The task uses 77 min and red."
        third = "The task uses 45 min and blue."
        both = "The task uses 77 min and blue."
        text.extend(
            [
                (q, first, both),
                (q, first, third if i % 2 else second),
                ("Red?", first, both),
                ("Red?", first, second if i % 2 else third),
            ]
        )
    return np.asarray(text)


class Toy:
    def __init__(self):
        self.count = 0

    def prepare(self, tokens, marks):
        return tokens

    def encode(self, tokens):
        return torch.ones(*tokens.shape, 3)

    def finish(self, x, loops, state):
        if loops != 1:
            raise AssertionError()
        self.count += 1
        return state

    def isolate(self, ids, loc, policy, w):
        if policy != "memory":
            raise AssertionError()
        self.count += 1
        return torch.ones(8), None, None

    def toggle(self, ids, loc, params, shared, enable):
        self.count += 1
        early = enable.repeat_interleave(2)[:, None].float().expand(-1, 3072)
        h = early + torch.arange(1, 9)[:, None]
        probe = h[:, 0]
        vec, diag = correction(h, probe, "gated")
        rows = shared.repeat_interleave(2)
        if rows.any():
            v, z = correction(h[rows], probe[rows], "always")
            z[:, 1] = -1
            vec[rows] = -v
            diag[rows] = z
        return probe - 4.5, vec, diag, h, early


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
        for name, values in (
            ("questions", examples()),
            ("weights", [1]),
            ("frozen", [2]),
        ):
            f = self.root / (name + ".npz")
            np.savez(f, text=values)
            self.enterContext(patch.object(run, name.upper(), run.io.sha(f)))
        self.enterContext(
            patch.object(run, "prior_params", return_value={"base": None})
        )
        self.enterContext(
            patch.object(
                run,
                "bw_params",
                return_value={
                    "bounded_directX": (torch.ones(7, 1), None, 1.0),
                    "boundedDrop_rtm": object(),
                },
            )
        )
        self.toy = Toy()
        self.load = self.enterContext(
            patch.object(run.Toggle, "load", return_value=self.toy)
        )
        self.prior = self.enterContext(
            patch.object(run, "prior_apply", return_value=torch.zeros(8))
        )
        self.enterContext(
            patch.object(run.core, "margin", return_value=torch.linspace(-2.0, 2.0, 8))
        )

    def test_stages(self):
        run.main(self.root, self.dest, True)
        self.load.assert_not_called()
        self.assertFalse(list(self.dest.iterdir()))
        run.main(self.root, self.dest)
        self.assertEqual(self.prior.call_count, 17)
        self.assertEqual(self.toy.count, 8 * 14)
        self.assertEqual(len(list(self.dest.glob("batch-*.npz"))), 128)
        manifest = self.dest / "toggle.json"
        raw = run.io.load(manifest, run.io.sha(manifest))
        self.assertEqual(score.diagnostics(raw)["earlyRows"], [64, 0, 48, 16])
        np.testing.assert_array_equal(raw["signal"].sum(axis=1), [4, 2] * 4)
        conflict = np.tile([True, False, True, False], (8, 1))
        yes = np.stack([np.ones_like(conflict), ~conflict], axis=2)
        english = np.tile([True, False, True, False], (8, 1))
        card = score.evaluate(raw, yes, conflict, english)
        check = score.check(raw, yes, conflict, english, run.schedule(), card)
        self.assertTrue(check["reproduced"])
        self.assertEqual(
            score.partitions(raw, yes, conflict, english)["falseSignal"]["rows"], 16
        )
        json.dumps(check, allow_nan=False)
        with self.assertRaises(RuntimeError):
            run.main(self.root, self.dest)
        corrupt = raw["early"].copy()
        corrupt[1, 0, 0, 0] = 1
        with self.assertRaises(ValueError):
            score.diagnostics({**raw, "early": corrupt})

    def test_no_unverified_input(self):
        with patch.object(run, "QUESTIONS", "wrong"), self.assertRaises(ValueError):
            run.main(self.root, self.dest)
        self.load.assert_not_called()

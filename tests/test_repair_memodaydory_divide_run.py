"""Check the full 27-arm worker against synthetic reports and a tiny encoder stub."""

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
    import rtm_repair_memodaydory_divide_run as run
    from rtm_repair_memodaydory_gap_model import paired_gap


from test_repair_memodaydory_toggle_run import Toy, examples


class GapToy(Toy):
    """Distinct, known unit endpoints, without loading a backbone."""

    _active = False
    _marks = _routing = _edit = _agreement = _held = _equal_rows = _enabled_rows = None

    def __init__(self):
        super().__init__()
        self.w = {"model.embed_tokens.weight": torch.empty(1, 1).expand(1000000, 3072)}
        self.end = torch.eye(8, 3072)
        self.report = self.end.roll(1, 0)

    def _clear(self):
        self._marks = None

    def prepare(self, ids, loc):
        self._marks = loc
        return ids

    def encode(self, tokens):
        x = torch.zeros(*tokens.shape, 3072)
        pos = torch.arange(8)
        x[pos, self._marks[:, 0]] = self.end
        x[pos, self._marks[:, 1]] = self.report
        return x

    def finish(self, x, loops, state):
        self._clear()
        return super().finish(x, loops, state)

    def gap_path(self, ids, loc, params, shared, enable, mode, reverse=False):
        base = self.toggle(ids, loc, params, shared, enable)
        step, gap, cap = paired_gap(self.end, params, mode)
        plan = step * enable.repeat_interleave(2)[:, None]
        if reverse:
            plan = -plan
        post = self.end + plan
        return *base[:4], post - self.end, self.end, gap, cap, plan, post


def maps():
    sigma = torch.tensor([0.7])
    a, v = torch.zeros(3073, 4), torch.zeros(4, 3072)
    a[:8:2, 0] = 0.01
    v[0, 8] = 1
    drop = torch.zeros(3073, 1)
    drop[:8:2] = 0.01
    full = torch.zeros(6145, 1)
    full[:3072] = drop[:-1]
    full[3072:3080:2] = 0.003
    return {
        "boundedDrop_directX": (drop, torch.ones(1, 1), sigma),
        "bounded_directX": (full, torch.ones(1, 1), sigma),
        "boundedDrop_rtm": (a, v, sigma),
    }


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
        self.enterContext(patch.object(run.toggle.core, "YN", (7, 8)))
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
                return_value=maps(),
            )
        )
        self.enterContext(patch.object(run.previous, "rss", return_value=1024))
        self.enterContext(patch.object(run.toggle, "rss", return_value=1024))
        self.toy = GapToy()
        self.load = self.enterContext(
            patch.object(run.GapPath, "load", return_value=self.toy)
        )
        self.prior = self.enterContext(
            patch.object(run.toggle, "prior_apply", return_value=torch.zeros(8))
        )
        self.enterContext(
            patch.object(
                run.toggle.core, "margin", return_value=torch.linspace(-2.0, 2.0, 8)
            )
        )

    def test_stages(self):
        run.main(self.root, self.dest, True)
        self.load.assert_not_called()
        self.assertFalse(list(self.dest.iterdir()))
        run.main(self.root, self.dest)
        self.assertEqual(self.prior.call_count, 17)
        self.assertEqual(self.toy.count, 8 * 25)
        self.assertEqual(len(list(self.dest.glob("batch-*.npz"))), 216)
        self.assertTrue((self.dest / "warm.npz").exists())
        manifest = self.dest / "divide.json"
        raw = run.io.load(manifest, run.io.sha(manifest))
        meta = json.loads(manifest.read_text())
        self.assertEqual(meta["order_seed"], 980302)
        self.assertEqual(meta["scoreSources"][18:], [6, 6, 6, 6, 10, 5, 0, 0, 5])
        self.assertEqual(meta["trace"], [7, 8, 9, 10, 18, 19, 20, 21])
        self.assertEqual(run.DIRECT, (*run.previous.DIRECT, 22, 23, 24, 25, 26))
        self.assertEqual(run.ARMS[:18], run.previous.ARMS)
        self.assertEqual(run.schedule().shape, (8, 27))
        np.testing.assert_array_equal(run.schedule(), raw["order"])
        np.testing.assert_array_equal(
            np.sort(raw["order"], axis=1), np.tile(np.arange(27), (8, 1))
        )
        np.testing.assert_array_equal(raw["signal"].sum(axis=1), [4, 2] * 4)
        for key in ("ns", "peak", "baseline"):
            self.assertEqual(raw[key].shape, (27, 8))
        scores = raw["scores"]
        self.assertEqual(scores.shape, (27, 8, 4, 2))
        numeric = raw["numeric"][..., None]
        for j, prior, disabled in ((18, 9, 8), (24, 17, 2), (25, 11, 2), (26, 12, 2)):
            np.testing.assert_array_equal(
                scores[j], np.where(numeric, scores[disabled], scores[prior])
            )
        enabled = np.repeat(raw["signal"], 2, axis=1)
        category = np.repeat(raw["signal"] & ~raw["numeric"], 2, axis=1)
        np.testing.assert_array_equal(raw["early"][4, :, :, 0], category)
        self.assertEqual(raw["diag"].shape, (8, 8, 8, 6))
        for key in ("early", "vectors", "h42"):
            self.assertEqual(raw[key].shape, (8, 8, 8, 3072))
        for key, state in (("xend", self.toy.end), ("report", self.toy.report)):
            np.testing.assert_array_equal(raw[key], np.tile(state.numpy(), (8, 1, 1)))
        for key in ("gap", "cap"):
            self.assertEqual(raw[key].shape, (5, 8, 4))
        np.testing.assert_allclose(raw["gap"], np.sqrt(2))
        np.testing.assert_allclose(raw["cap"][:3], 0.05)
        np.testing.assert_allclose(raw["cap"][3:], 0.035)
        planned = raw["planned"]
        self.assertEqual(planned.shape, (3, 8, 8, 3072))
        np.testing.assert_array_equal(planned[1], -planned[0])
        np.testing.assert_array_equal(planned[:, :, ::2], -planned[:, :, 1::2])
        np.testing.assert_allclose(
            planned[0, :, ::2, 8], raw["signal"] * 0.01 / np.sqrt(2 + (1 / 16) ** 2)
        )
        np.testing.assert_allclose(planned[2, :, ::2, 8], raw["signal"] * 0.005)
        np.testing.assert_array_equal(raw["post"], raw["xend"] + planned)
        np.testing.assert_array_equal(raw["early"][5:], raw["post"] - raw["xend"])
        self.assertEqual(raw["adjustment"].shape, (2, 8, 8))
        np.testing.assert_array_equal(raw["adjustment"][:, ~enabled], 0)
        np.testing.assert_array_equal(
            raw["margins"], np.stack([scores[2].reshape(8, 8)] * 2)
        )
        self.assertFalse(np.array_equal(raw["adjustment"][0], raw["adjustment"][1]))
        np.testing.assert_array_equal(
            scores[22:24].reshape(2, 8, 8), raw["margins"] + raw["adjustment"]
        )
        with self.assertRaises(RuntimeError):
            run.main(self.root, self.dest)

    def test_endpoint_mismatch_rejected_independent_of_order(self):
        direct = run.gap_direct

        def corrupt(net, ids, loc, params, enable, mode):
            fields = list(direct(net, ids, loc, params, enable, mode))
            if params[0].shape[0] == 6145:
                fields[index] = fields[index] + 1
            return tuple(fields)

        for index, key in ((3, "xend"), (4, "report")):
            dest = self.root / key
            dest.mkdir()
            with (
                patch.object(run, "gap_direct", corrupt),
                self.assertRaisesRegex(
                    ValueError, f"Inconsistent encoded endpoint {key}"
                ),
            ):
                run.main(self.root, dest)
            self.assertFalse((dest / "divide.json").exists())

    def test_category_gate_rechecked(self):
        measure = run.measure

        def corrupt(*args):
            if args[4] == 18:
                with patch.object(run, "normalize", side_effect=lambda q: q):
                    return measure(*args)
            return measure(*args)

        with (
            patch.object(run, "measure", corrupt),
            self.assertRaisesRegex(ValueError, "category gate"),
        ):
            run.main(self.root, self.dest)
        self.assertFalse((self.dest / "divide.json").exists())

    def test_no_unverified_input(self):
        with patch.object(run, "QUESTIONS", "wrong"), self.assertRaises(ValueError):
            run.main(self.root, self.dest)
        self.load.assert_not_called()

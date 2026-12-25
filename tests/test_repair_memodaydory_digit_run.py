"""Check digit gates and all 33 CPU paths on synthetic strings and a stub reader."""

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
    import rtm_repair_memodaydory_digit_run as run
    from test_repair_memodaydory_divide_run import GapToy, maps


from test_repair_memodaydory_toggle_run import examples


def digit_examples():
    text = examples()
    for i in range(8):
        left, right = ("61", "68") if i % 2 else ("42", "49")
        text[4 * i, 1] = text[4 * i, 1].replace("45", left)
        text[4 * i, 2] = text[4 * i, 2].replace("77", right)
    return text


@unittest.skipIf(torch is None, "requires torch")
class Proximity(unittest.TestCase):
    def test_prefix_only_and_order_invariance(self):
        q = "Does the tool take more than 1 h?"
        rows = [
            (q, "41 min", "49 min"),
            (q, "61 min", "69 min"),
            (q, "65 min", "65 min"),
            ("Red?", "41 min", "49 min"),
        ]
        for records in (rows, [(q, b, a) for q, a, b in rows]):
            near, boundary = run.proximity(records)
            self.assertEqual((near.dtype, boundary.dtype), (torch.bool, torch.bool))
            self.assertEqual(near.tolist(), [True, False, False, False])
            self.assertEqual(boundary.tolist(), [False, True, False, False])
        other = [
            (q, "1 min", "2 min"),
            (q, "59 min", "60 min"),
            ("0.65 m 미만?", "62 cm", "68 cm"),
            (q, "151 min", "159 min"),
        ]
        near, boundary = run.proximity(other)
        self.assertEqual(near.tolist(), [False, False, False, True])
        self.assertEqual(boundary.tolist(), [False, False, True, False])

    def test_reject_invalid_units_or_records(self):
        for invalid in (
            [],
            [("a", "b")] * 4,
            [("1 h?", "48 min", "49 ms")] * 4,
            [("1 h?", "48 min 2 min", "49 min")] * 4,
        ):
            with self.assertRaises(ValueError):
                run.proximity(invalid)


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
            ("questions", digit_examples()),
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
        self.enterContext(patch.object(run.divide, "rss", return_value=1024))
        self.enterContext(patch.object(run.divide.previous, "rss", return_value=1024))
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
        self.assertEqual(self.toy.count, 8 * 31)
        self.assertEqual(len(list(self.dest.glob("batch-*.npz"))), 264)
        self.assertTrue((self.dest / "warm.npz").exists())
        manifest = self.dest / "digit.json"
        raw = run.io.load(manifest, run.io.sha(manifest))
        meta = json.loads(manifest.read_text())
        self.assertEqual(meta["order_seed"], 980502)
        self.assertEqual(meta["scoreSources"][27:], [6, 6, 0, 0, 5, 6])
        self.assertEqual(meta["trace"], [*run.divide.TRACED, 27, 28, 32])
        self.assertEqual(run.DIRECT, (*run.divide.DIRECT, 29, 30, 31))
        self.assertEqual(run.ARMS[:27], run.divide.ARMS)
        self.assertEqual(run.schedule().shape, (8, 33))
        np.testing.assert_array_equal(run.schedule(), raw["order"])
        np.testing.assert_array_equal(
            np.sort(raw["order"], axis=1), np.tile(np.arange(33), (8, 1))
        )
        for key in ("ns", "peak", "baseline"):
            self.assertEqual(raw[key].shape, (33, 8))
        near = np.zeros((8, 4), dtype=bool)
        boundary, shared = near.copy(), near.copy()
        near[::2, 0] = True
        boundary[1::2, 0] = True
        shared[1::2, 1] = True
        for key, control in (
            ("shared", shared),
            ("near", near),
            ("boundary", boundary),
        ):
            self.assertEqual(raw[key].dtype, np.bool_)
            np.testing.assert_array_equal(raw[key], control)
        grouped = shared | near
        base = run.TRACED.index(8)
        for j, mask in ((27, grouped), (28, grouped | boundary), (32, shared)):
            k = run.TRACED.index(j)
            np.testing.assert_array_equal(raw["h42"][k], raw["h42"][base])
            np.testing.assert_array_equal(raw["early"][k], 0)
            rows = np.repeat(mask, 2, axis=1)
            np.testing.assert_array_equal(raw["diag"][k, :, :, 1] == -1, rows)
            for key in ("diag", "vectors"):
                np.testing.assert_array_equal(raw[key][k, ~rows], raw[key][base, ~rows])
        scores = raw["scores"]
        self.assertEqual(scores.shape, (33, 8, 4, 2))
        for j, source in ((29, 2), (30, 24), (31, 26), (32, 8)):
            before = scores[source]
            average = (before[:, :, 0] + before[:, :, 1]) / 2
            expected = np.where(grouped[:, :, None], average[:, :, None], before)
            np.testing.assert_array_equal(scores[j], expected)
        np.testing.assert_array_equal(raw["early"][5:8], raw["post"] - raw["xend"])
        self.assertEqual(raw["adjustment"].shape, (2, 8, 8))
        with self.assertRaises(RuntimeError):
            run.main(self.root, self.dest)

    def test_group_counts_checked_before_model_load(self):
        path = self.root / "questions.npz"
        np.savez(path, text=examples())
        with (
            patch.object(run, "QUESTIONS", run.io.sha(path)),
            self.assertRaisesRegex(ValueError, "observation counts"),
        ):
            run.main(self.root, self.dest, True)
        self.load.assert_not_called()

    def test_measured_digit_groups_rechecked(self):
        original = run.measure

        def corrupt(*args):
            if args[4] == 27:
                mask = torch.zeros(4, dtype=torch.bool)
                with patch.object(run, "proximity", return_value=(mask, mask)):
                    return original(*args)
            return original(*args)

        with (
            patch.object(run, "measure", corrupt),
            self.assertRaisesRegex(ValueError, "digit groups"),
        ):
            run.main(self.root, self.dest)
        self.assertFalse((self.dest / "digit.json").exists())

    def test_no_unverified_input(self):
        with patch.object(run, "QUESTIONS", "wrong"), self.assertRaises(ValueError):
            run.main(self.root, self.dest)
        self.load.assert_not_called()

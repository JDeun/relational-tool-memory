"""Synthetic archives and unedited CPU prefill checks."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_recap_collect as recap
    from rtm_repair_memodaydory_head_toy import fixture


@unittest.skipIf(torch is None, "requires torch")
class RecapTests(unittest.TestCase):
    def test_passive_endpoints(self):
        cfg, w, ids, loc, _ = fixture(torch.float32, 987784)
        model = recap.Sites(cfg, w, chunk=2)
        with patch.object(recap.core, "YN", (1, 2)):
            margin, trace = model.sites(ids, loc, tuple(range(52)))
            row = recap.capture(model, ids, loc, width=8)
        np.testing.assert_array_equal(
            row["states"],
            torch.stack([trace[j] for j in (16, 20, 22, 25, 27, 31, 42)]).numpy(),
        )
        np.testing.assert_array_equal(row["lengths"], loc[:, 0].numpy() + 1)
        np.testing.assert_array_equal(row["margin"], margin.numpy())

    def test_archive_isolation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "toy.npz"
            text = np.full((2, 32, 3), "toy")
            for data in (
                {"text": text, "history": [0]},
                {"text": text[0]},
                {"text": np.ones(text.shape)},
            ):
                np.savez(path, **data)
                with (
                    patch.object(recap, "QUESTIONS", recap.io.sha(path)),
                    self.assertRaises(ValueError),
                ):
                    recap.text_only(path)
            np.savez(path, text=text)
            with patch.object(recap, "QUESTIONS", "x"), self.assertRaises(ValueError):
                recap.text_only(path)

    def test_two_panel_order(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            dest = folder / "out"
            dest.mkdir()
            path = folder / "questions.npz"
            text = np.stack([np.full((32, 3), str(i)) for i in range(2)])
            np.savez(path, text=text)

            def prepare(_, t):
                return [(8 * int(t[0, 0]) + b, None) for b in range(8)]

            def capture(_, i, loc):
                return {"margin": np.full(8, i, np.float32)}

            with (
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                patch.object(recap, "QUESTIONS", recap.io.sha(path)),
                patch.object(recap, "prepare", side_effect=prepare) as prep,
                patch.object(recap.Sites, "load") as load,
                patch.object(recap, "capture", side_effect=capture) as cap,
                patch.object(torch, "set_num_threads"),
                patch("builtins.print"),
            ):
                recap.collect(folder, dest)
            load.assert_called_once_with(folder, chunk=2)
            self.assertEqual(prep.call_count, 2)
            self.assertEqual(cap.call_count, 16)
            with np.load(dest / "recap.npz", allow_pickle=False) as raw:
                np.testing.assert_array_equal(
                    raw["margin"][:, :, 0], np.arange(16).reshape(2, 8)
                )

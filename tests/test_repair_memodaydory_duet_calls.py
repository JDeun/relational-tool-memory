"""Only mocked episodes, target calls and prefill tensors."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import rtm_repair_memodaydory_duet_calls as calls


class Calls(unittest.TestCase):
    def test_stage_order(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(calls, "target", return_value=1) as label,
            patch.object(calls, "episode", return_value={}),
            patch.object(calls, "prompts", return_value=[]),
            patch.object(calls, "indices", return_value=[(1,)]),
        ):
            dest = Path(folder) / "calls"
            with self.assertRaises(ValueError):
                calls.collect(dest, "train")
            calls.collect(dest, "history")
            with self.assertRaises(FileExistsError):
                calls.collect(dest, "history")
            label.assert_not_called()
            calls.collect(dest, "train")
            for stage in ("validation", "train", "test"):
                with self.assertRaises(ValueError):
                    calls.collect(dest, stage)
            label.assert_called_once()
            for name in ("predictions.json", "outputs.sha256", "capture.sha256"):
                (dest / name).touch()
            calls.collect(dest, "validation")
            with self.assertRaises(ValueError):
                calls.collect(dest, "validation")
            self.assertEqual(label.call_count, 2)

    def test_last_token(self):
        try:
            import torch
            from rtm_repair_memodaydory_duet_capture import hidden
        except ModuleNotFoundError as exc:
            if exc.name != "torch":
                raise
            self.skipTest("requires torch")

        class Net:
            def __init__(self):
                self.w = {
                    "model.embed_tokens.weight": torch.arange(10).float().reshape(5, 2)
                }

            def layer(self, h, j):
                return h + j

        net = Net()
        h, n = hidden(net, [[1, 2], [1, 3, 4]])
        self.assertEqual(n.tolist(), [2, 3])
        self.assertEqual(h.tolist(), [[19, 20], [23, 24]])

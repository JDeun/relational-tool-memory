"""Exercise private capture in memory with toy text and model doubles."""

import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_ferry_capture as ferry


class Toy:
    def __init__(self):
        self.w = {
            "model.embed_tokens.weight": torch.arange(10, dtype=torch.float32)[
                :, None
            ].expand(-1, 2),
            "model.layers.7.norm.weight": torch.ones(2),
        }
        self.start = 8
        self.c = {"layer_types": ["linear_attention"] * 8}

    def layer(self, x, j):
        return x + (j + 1)

    def norm(self, x):
        return x

    def mix(self, x, path, kind):
        if path != "model.layers.7.mixer." or kind != "linear_attention":
            raise ValueError("Expected layer 7 linear attention")
        return torch.full_like(x, 8)


class Digits:
    @staticmethod
    def encode(text, *, add_special_tokens):
        if add_special_tokens:
            raise ValueError("Unexpected special tokens")
        return SimpleNamespace(ids=list(map(int, text)))


@unittest.skipIf(torch is None, "requires torch")
class FerryCapture(unittest.TestCase):
    def test_globally_padded_batches(self):
        prompts = {
            "segments": [["24", "5555"]] * 94 + [["24", "9999"], ["7", "333333333"]],
            "general": ["22", "2234"] * 4,
        }
        save = Mock()
        out = io.StringIO()
        tok = SimpleNamespace(
            Tokenizer=SimpleNamespace(from_file=Mock(return_value=Digits()))
        )
        src, dest = Path("src"), Path("dest")

        def capture(net, h, stops, ends):
            self.assertFalse(torch.is_grad_enabled())
            self.assertEqual(h.shape, (8, 11, 2))
            self.assertEqual(h.dtype, torch.float32)
            return {"stops": stops, "ends": ends, "h6": h}

        with (
            patch.dict(sys.modules, tokenizers=tok),
            patch.object(Path, "read_text", return_value=json.dumps(prompts)),
            patch.object(ferry, "_load", return_value=Toy()),
            patch.object(ferry.native, "prepare", side_effect=capture),
            redirect_stdout(out),
        ):
            ferry.capture(src, dest, save)
        self.assertEqual(
            out.getvalue().splitlines(), [f"completed batch {i}" for i in range(12)]
        )
        save.assert_called_once()
        self.assertEqual(
            save.call_args.args[:-1], (dest, "capture", src, ["prompts.json"])
        )
        arrays = save.call_args.args[-1]
        self.assertEqual(arrays["text"].shape, (96, 4, 2))
        self.assertEqual(arrays["stops"].tolist(), [2] * 95 + [1])
        self.assertEqual(arrays["lengths"].tolist(), [7] * 95 + [11])
        self.assertEqual(arrays["ends"].tolist(), [6] * 95 + [10])
        self.assertEqual(arrays["text"][0, :, 0].tolist(), [24, 25, 31, 32])
        self.assertEqual(arrays["text"][-1, :, 0].tolist(), [28, 28, 35, 35])
        self.assertEqual(arrays["text"][0].tolist(), arrays["text"][-2].tolist())
        self.assertNotEqual(arrays["h6"][0, 3, 0], arrays["h6"][-2, 3, 0])
        self.assertEqual(arrays["generalIdentity"].tolist(), [True] * 8)
        self.assertEqual(arrays["generalIdentity"].dtype.kind, "b")

    def test_controls_include_every_real_token(self):
        net = Toy()

        def changed(x, path, kind):
            out = torch.full_like(x, 8)
            out[0, 2] = 0
            out[1, 0] = 0
            out[2, -1] = 0
            return out

        net.mix = changed
        self.assertEqual(
            ferry._general(net, Digits(), ["2", "22", "22"]).tolist(),
            [True, False, False],
        )

    def test_segment_checks(self):
        for row in (["12", "123"], ["", "1234"], ["abc"], [1, "1234"]):
            with self.assertRaises(ValueError):
                ferry._segments(Digits(), [row])

    def test_pinned_load_extends_only_layers_six_and_seven(self):
        path = Path("checkpoint")
        mapping = {f"model.layers.{j}.toy": f"shard-{j}" for j in (5, 6, 7, 8)}
        shard = MagicMock()
        shard.__enter__.return_value.get_tensor.return_value = torch.ones(
            2, dtype=torch.bfloat16
        )
        open_shard = Mock(return_value=shard)
        with (
            patch.dict(sys.modules, safetensors=SimpleNamespace(safe_open=open_shard)),
            patch.object(ferry, "load_native", return_value=Toy()) as load,
            patch.object(
                Path, "read_text", return_value=json.dumps({"weight_map": mapping})
            ),
        ):
            net = ferry._load(path)
        load.assert_called_once_with(path, prefill=True)
        self.assertEqual(open_shard.call_count, 2)
        for j in (6, 7):
            open_shard.assert_any_call(
                path / f"shard-{j}", framework="pt", device="cpu"
            )
            self.assertEqual(net.w[f"model.layers.{j}.toy"].dtype, torch.float32)
        for j in (5, 8):
            self.assertNotIn(f"model.layers.{j}.toy", net.w)

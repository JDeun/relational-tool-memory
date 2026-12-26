"""CPU-only span replay and unpadded decoder checks for both calling styles."""

import unittest
from types import SimpleNamespace

import numpy as np
from rtm_repair_memotwoacct_collect import collect, encode

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


class Tokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, text, *, add_special_tokens):
        self.calls.append((text, add_special_tokens))
        ids = [1] if add_special_tokens else []
        return SimpleNamespace(input_ids=ids + [2 + ord(c) % 101 for c in text])


class TestEncode(unittest.TestCase):
    def test_offsets_and_ordinary(self):
        tok = Tokenizer()
        tokens, bounds = encode(tok, [["A", "B", "물음", "!"], ["", "", "", "hi"]])
        self.assertEqual(
            tok.calls,
            [
                ("A", True),
                ("\nB", False),
                ("\n물음", False),
                ("\n!", False),
                ("hi", True),
            ],
        )
        np.testing.assert_array_equal(bounds[0], [[0, 2], [2, 4], [4, 7], [7, 9]])
        np.testing.assert_array_equal(bounds[1], [[0, 0]] * 3 + [[0, 3]])
        np.testing.assert_array_equal(tokens[1, 3:], -1)
        np.testing.assert_array_equal(tokens[:, 0], 1)
        np.testing.assert_array_equal(tokens[0, [2, 4, 7]], 12)

    def test_no_missing_action_or_empty_panel(self):
        for parts in ([], [["a", "b"]], [["a", "b", "c", ""]]):
            with self.assertRaises(ValueError):
                encode(Tokenizer(), parts)


if torch is not None:

    class Block(torch.nn.Module):
        def forward(self, hidden_states, per_layer_input=None):
            return hidden_states + 1

    class Backbone(torch.nn.Module):
        def __init__(self, shared=None, fault=None):
            super().__init__()
            self.blocks = torch.nn.ModuleList(Block() for _ in range(7))
            text = SimpleNamespace(layers=self.blocks)
            if shared is not None:
                text.first_kv_shared_layer_idx = shared
            self.model = SimpleNamespace(language_model=text)
            self.shared, self.fault = shared, fault
            self.batches = []
            self.eval()

        def forward(self, *, input_ids, use_cache, logits_to_keep):
            if (
                torch.is_grad_enabled()
                or use_cache
                or (input_ids < 0).any()
                or len(input_ids) > 8
            ):
                raise AssertionError(
                    "Unexpected cache, gradients, padding or batch size"
                )
            self.batches.append((*input_ids.shape, logits_to_keep))
            x = torch.stack((input_ids, input_ids * 2), dim=-1).bfloat16()
            for i, block in enumerate(self.blocks):
                if i == self.shared:
                    x = x[:, -logits_to_keep:]
                if i == 2 and self.fault == "short":
                    x = x[:, -1:]
                if i == 2 and self.fault == "missing":
                    continue
                if self.shared is None:
                    x = block(hidden_states=x)
                else:
                    x = block(x, torch.ones_like(x))
                if i == 2 and self.fault == "repeat":
                    x = block(x)
            if self.fault == "abort":
                raise RuntimeError("interrupted")
            logits = torch.zeros((len(x), logits_to_keep, 131))
            logits.scatter_(-1, x[:, -logits_to_keep:, :1].long(), 1)
            if self.fault == "nan":
                logits[0, -1, 0] = torch.nan
            return SimpleNamespace(logits=logits)


@unittest.skipIf(torch is None, "Requires PyTorch")
class TestFeatures(unittest.TestCase):
    def test_unpadded_replay_and_gemma_truncation(self):
        parts = np.asarray(
            [["A", "B", "see", chr(65 + i)] for i in range(17)]
            + [["", "", "", "Go"], ["C", "한글", "?", "next"]]
        )
        for shared in (None, 5, 2):
            net = Backbone(shared)
            z = collect(net, Tokenizer(), parts, "cpu")
            self.assertEqual(
                set(z), {"means", "last", "top", "tokens", "bounds", "depth"}
            )
            self.assertEqual(z["depth"].shape, ())
            self.assertEqual(int(z["depth"]), 2)
            self.assertEqual(z["means"].dtype, np.float32)
            self.assertEqual(z["last"].dtype, np.float32)
            self.assertEqual(z["top"].dtype, np.int64)
            self.assertEqual([b[0] for b in net.batches[:3]], [8, 8, 1])
            for _, width, keep in net.batches:
                self.assertEqual(keep, width if shared == 2 else 1)
            for i, tokens in enumerate(z["tokens"]):
                live = tokens[tokens >= 0]
                raw = np.stack((live, live * 2), axis=-1) + 2
                np.testing.assert_array_equal(z["last"][i], raw[-1])
                self.assertEqual(z["top"][i], live[-1] + len(net.blocks))
                for j, (a, b) in enumerate(z["bounds"][i]):
                    want = raw[a:b].mean(0) if b > a else np.zeros(2)
                    np.testing.assert_allclose(z["means"][i, j], want, rtol=1e-6)
            self.assertFalse(net.blocks[2]._forward_pre_hooks)

    def test_hook_cleanup(self):
        for fault in ("abort", "short", "missing", "repeat", "nan"):
            net = Backbone(fault=fault)
            with self.assertRaises(RuntimeError if fault == "abort" else ValueError):
                collect(net, Tokenizer(), [["A", "B", "C", "?"]], "cpu")
            self.assertFalse(net.blocks[2]._forward_pre_hooks)
        with self.assertRaises(ValueError):
            collect(Backbone().train(), Tokenizer(), [["A", "B", "C", "?"]], "cpu")


if __name__ == "__main__":
    unittest.main()

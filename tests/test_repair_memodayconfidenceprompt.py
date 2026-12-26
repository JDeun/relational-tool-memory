"""Synthetic prompt routing, padding and score checks on CPU."""

import unittest
from types import SimpleNamespace

import numpy as np
from test_repair_memodayconfidencepair import torch, toy_block

if torch is not None:
    from rtm_repair_memodayconfidencepair_layer import mix
    from rtm_repair_memodayconfidenceprompt_layer import ARMS, IDS, prepare


def _ids(text):
    return [1] + [ord(c) % 100 for c in text]


class Tokenizer:
    def __init__(self):
        self.log = []

    def __call__(self, text, add_special_tokens):
        if not add_special_tokens:
            raise ValueError("Expected special tokens")
        self.log.append(text)
        return SimpleNamespace(input_ids=_ids(text))


class Net:
    def __init__(self, block, embed):
        layers = [None] * 16 + [block]
        self.model = SimpleNamespace(language_model=SimpleNamespace(layers=layers))
        self.embed = embed

    def __call__(self, input_ids, use_cache, logits_to_keep):
        self.tokens = input_ids
        # Padding past the actual answer changes the cumulative state.
        self.model.language_model.layers[16](self.embed[input_ids].cumsum(1))
        raise RuntimeError("Backbone failed to stop at the pre-MLP hook")


@unittest.skipIf(torch is None, "Requires torch")
class ConfidencePrompt(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(381)
            self.embed = torch.randn(100, 7)
            self.blocks = [toy_block(g, functional=g) for g in (False, True)]
        self.heads = {}
        rng = np.random.default_rng(43)
        for key in ("direct", "post", "shared"):
            for part in ("loc", "sd", "w", "bias"):
                a = rng.standard_normal((2,) if part == "bias" else (2, 7))
                self.heads[key + "_" + part] = abs(a) + 0.5 if part == "sd" else a

    def reference(self, block, gemma, lang, texts, side, level):
        # Encode each report separately, without any padding or token selection.
        x = torch.stack([self.embed[_ids(t)].cumsum(0)[-1] for t in texts])
        z = block(x)

        def read(state, key):
            loc, sd, w, b = (
                self.heads[key + "_" + k][lang] for k in ("loc", "sd", "w", "bias")
            )
            return ((state.numpy() - loc) / sd * w).sum(-1) + b

        p = (8 - level if side else level) / 8
        prod = mix(block, x[:, None], torch.tensor([p]), gemma)[0]
        score = read(prod, "shared")[0]
        direct = read(x, "direct")
        shared = read(z, "shared")
        return (
            score,
            score,
            direct[side],
            read(z, "post")[side],
            shared[side],
            direct @ [p, 1 - p],
            shared @ [p, 1 - p],
            direct[side],
        )

    def check_routes(self, block, gemma, lang):
        net, tok = Net(block, self.embed), Tokenizer()
        run = prepare(net, tok, self.heads, gemma)
        norm = (
            block.pre_feedforward_layernorm if gemma else block.post_attention_layernorm
        )
        hooks = tuple(norm._forward_pre_hooks)
        if lang:
            q, reports = "질문은?", ("그렇다", "아니다, 그렇지 않다.")
            texts = [f"질문: {q}\n보고: {r}\n답:" for r in reports]
        else:
            q, reports = "What?", ("Yes", "No, never")
            texts = [f"Question: {q}\nReport: {r}\nAnswer:" for r in reports]
        for side in (0, 1):
            for level in range(4, 9):
                ref = self.reference(block, gemma, lang, texts, side, level)
                for arm, expected in enumerate(ref):
                    with self.subTest(
                        gemma=gemma, lang=lang, arm=ARMS[arm], side=side, level=level
                    ):
                        tok.log.clear()
                        score, rows, count, total = run(
                            arm, lang, q, reports, side, level
                        )
                        self.assertEqual(tuple(norm._forward_pre_hooks), hooks)
                        self.assertEqual(score.ndim, 0)
                        self.assertEqual(score.dtype, torch.float32)
                        self.assertAlmostEqual(score.item(), expected, delta=1e-4)
                        pair = arm in (0, 5, 6, 7) or (arm == 1 and level < 8)
                        prompts = texts if pair else [texts[side]]
                        self.assertEqual(tok.log, prompts)
                        ids = [_ids(t) for t in prompts]
                        width = max(map(len, ids))
                        padded = [r + [r[-1]] * (width - len(r)) for r in ids]
                        self.assertEqual(net.tokens.tolist(), padded)
                        self.assertEqual(rows, len(prompts))
                        self.assertEqual(count, sum(map(len, ids)))
                        self.assertEqual(total, rows * width)

    def test_routes_and_counts(self):
        self.assertEqual(IDS, (0, 0, 3, 4, 5, 6, 8, 3))
        with torch.inference_mode():
            for gemma, block in enumerate(self.blocks):
                for lang in (0, 1):
                    self.check_routes(block, gemma, lang)

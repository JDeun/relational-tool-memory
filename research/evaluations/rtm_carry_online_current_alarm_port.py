"""R2300–2302. Port the two frozen attention writes to OLMo 2 and Gemma 4."""

import json
import sys
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_alarm_size as source
import torch
from torch.nn import functional as F

net = source.model.net
attention = net.base.attention
MODELS = {
    "olmo-1b": (
        "a1847dff35000b4271fa70afc5db10fd29fedbdf",
        16,
        [15528, 5614, 58671, 28101],
    ),
    "gemma-e2b": (
        "433813a669639fd7eaa83155828e9000ed357d53",
        8,
        [10385, 6692, 58615, 28251],
    ),
}
FILES = {
    "olmo-1b": {
        "rtm-source.json": "1c8583a11624138b6fc0cb92d2c8cb4d1e001f1b1abdde2f1b877982e2088ec6",
        "config.json": "3dc581384d61b3366fc34a95d12c20e595014ea62352469c17c3e3a77f32882a",
        "tokenizer.json": "73fd5254624f39a88e3faac6a8e11300fc3c735ed37880d4f4f08db898eaecca",
        "model-00001-of-00002.safetensors": "c52e4ac8bf4867e698d908f9e8c2b84aa891b91dff066d46bf2a7cf453ad77fb",
        "model-00002-of-00002.safetensors": "5f80762572fe28aca49b01b98895d96ca529b9792fc10925a977a161ad768d30",
        "model.safetensors.index.json": "704e57695805a67b0c43220e60e31cf43948c387f39799b82b260bb4df8180e6",
    },
    "gemma-e2b": {
        "rtm-source.json": "a0401a8a875f9ae6838b1343d7d280f3a2888ec917e0a932ca64ff1c6579e736",
        "config.json": "e5faef0dd1a8f2437f6010721146b85433eaa90e679ef011e803c7ffefae73b8",
        "tokenizer.json": "9cad58a1ba9824a35574be51e8c9dcc2164a662cdfe56b1b008e06a231f80f0b",
        "model.safetensors": "76dc84a5a805a2c8b91e9ccc00b8dbf8f4a99bf0d56ab25832f6e6addd4f7f57",
    },
}


def expand(z, heads):
    assert z.shape[1:] == (8, 2) and heads in (8, 16)
    return z.repeat_interleave(heads // 8, dim=1)


class Norm(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        self.eps = (
            original.eps if hasattr(original, "eps") else original.variance_epsilon
        )
        self.register_buffer(
            "weight", original.weight.double() if hasattr(original, "weight") else None
        )

    def forward(self, x):
        result = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
        return result if self.weight is None else result * self.weight


def precise(block):
    copy = deepcopy(block).double()
    for name, m in list(copy.named_modules()):
        if name and type(m).__name__ in ("Gemma4RMSNorm", "Olmo2RMSNorm"):
            copy.set_submodule(name, Norm(m))
    return copy


def doubles(x):
    if isinstance(x, torch.Tensor):
        return x.double() if x.is_floating_point() else x
    if isinstance(x, tuple):
        return tuple(map(doubles, x))
    if isinstance(x, dict):
        return {k: doubles(v) for k, v in x.items()}
    return x


class Reader:
    def __init__(self, path, name):
        from transformers import (
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
            AutoTokenizer,
        )

        for f, sha in FILES[name].items():
            assert source.model.sha(path / f) == sha
        revision, self.heads, ids = MODELS[name]
        assert (
            json.loads((path / "rtm-source.json").read_text())["revision"] == revision
        )
        self.gemma = name == "gemma-e2b"
        loader = AutoModelForImageTextToText if self.gemma else AutoModelForCausalLM
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        self.model = (
            loader.from_pretrained(
                path,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                dtype=torch.float32,
                attn_implementation="eager",
            )
            .eval()
            .requires_grad_(False)
        )
        assert not any(p.requires_grad for p in self.model.parameters())
        text = self.model.model.language_model if self.gemma else self.model.model
        self.block = precise(text.layers[-1])
        self.norm = Norm(text.norm)
        self.head = self.model.lm_head.weight[ids].double()
        self.cap = getattr(text.config, "final_logit_softcapping", None)
        assert text.config.num_attention_heads == self.heads
        prompt = self.tokenizer(net.base.PROMPT, return_tensors="pt").input_ids
        pieces = [self.tokenizer.decode([i]) for i in prompt[0].tolist()]
        self.positions = [pieces.index(w) for w in (" experience", " relation")]
        assert self.positions == ([4, 8] if self.gemma else [3, 7])
        assert [
            self.tokenizer(w, add_special_tokens=False).input_ids
            for w in net.base.WORDS
        ] == [[i] for i in ids]

        def save(_m, args, kw):
            self.x = doubles(args[0] if args else kw["hidden_states"])
            self.kw = doubles({k: v for k, v in kw.items() if k != "hidden_states"})
            if self.gemma and len(args) > 1:
                self.kw["per_layer_input"] = doubles(args[1])

        with (
            torch.no_grad(),
            text.layers[-1].register_forward_pre_hook(save, with_kwargs=True),
        ):
            text(input_ids=prompt, use_cache=False)
        assert self.kw.get("past_key_values") is None
        self.zero = self.full(torch.zeros((1, 8, 2), dtype=torch.float64), True)
        self.h, self.scale = net.mixed_jacobian(self.cached)

    @torch.no_grad()
    def ordinary(self):
        return torch.cat(
            [
                self.model(
                    input_ids=self.tokenizer(p, return_tensors="pt").input_ids,
                    use_cache=False,
                    logits_to_keep=1,
                ).logits[:, -1]
                for p in attention.qwen.ORDINARY
            ]
        )

    def output(self, h):
        logits = self.norm(h[:, -1]) @ self.head.T
        return self.cap * (logits / self.cap).tanh() if self.cap else logits

    @torch.no_grad()
    def full(self, z, capture=False):
        # Recompute real attention on the captured prefix. Bias only the last query.
        n = len(z)
        a = self.block.self_attn
        mod = sys.modules[type(a).__module__]
        eager = mod.eager_attention_forward

        def mask(m, q, k, v, attention_mask, *args, **kw):
            assert m is a
            if self.gemma:
                # Shared keys and values come from an earlier float32 block.
                k, v = k.to(q), v.to(q)
            t = q.size(-2)
            delta = q.new_zeros(n, self.heads, t, k.size(-2))
            delta[:, :, -1, self.positions] = 4 * expand(z, self.heads).tanh()
            if attention_mask is not None:
                delta = delta + attention_mask

            def soft(x, dim=None, **kwargs):
                assert x.dtype == torch.float64
                return torch.softmax(x, dim=dim)

            with patch.object(F, "softmax", soft):
                out, weight = eager(m, q, k, v, delta, *args, **kw)
            if capture:
                values = v.repeat_interleave(m.num_key_value_groups, dim=1)
                avg = out[:, -1].unsqueeze(-2)
                diff = values[:, :, self.positions] - avg
                self.mass = weight[:, :, -1, self.positions]
                self.dictionary = torch.einsum(
                    "hkd,ohd->hko",
                    diff[0],
                    a.o_proj.weight.reshape(-1, self.heads, v.shape[-1]),
                ).reshape(self.heads * 2, -1)
                self.origin = a.o_proj(out[:, -1].reshape(1, -1))
            return out, weight

        args = self.kw.copy()
        if self.gemma:
            args["per_layer_input"] = args["per_layer_input"].expand(n, -1, -1)
        with patch.object(mod, "eager_attention_forward", mask):
            return self.output(self.block(self.x.expand(n, -1, -1), **args))

    def cached(self, z):
        c = attention.coefficients(expand(z, self.heads), self.mass)
        y = self.origin + c.flatten(1) @ self.dictionary
        args = {}
        if self.gemma:
            args["per_layer_input"] = self.kw["per_layer_input"][:, -1:]
        with patch.object(
            self.block.self_attn, "forward", return_value=(y[:, None], None)
        ):
            return self.output(
                self.block(self.x[:, -1:].expand(len(z), -1, -1), **args)
            )


def prepare(path, name):
    assert source.model.sha(source.INPUT) == source.SOURCE
    assert source.model.sha(source.WEIGHTS) == source.LOCK
    with np.load(source.INPUT) as f, np.load(source.WEIGHTS) as w:
        assert str(f["source"]) == str(w["source"])
        assert str(w["prompt"]) == net.base.PROMPT
        np.testing.assert_array_equal(w["ids"], net.base.IDS)
        x = f["x"].reshape(-1, 2, 8)
        a = torch.from_numpy(w["internal"])
    assert x.shape == (10368, 2, 8)
    unique, idx = np.unique(x, axis=0, return_inverse=True)
    idx = idx.reshape(-1)
    np.testing.assert_array_equal(unique[idx], x)
    rows = torch.from_numpy(unique)
    start = perf_counter()
    reader = Reader(path, name)
    before = reader.ordinary()
    h, scale = reader.h, reader.scale
    compact = source.matrix(a, h, scale)
    print(name, len(rows), scale, flush=True)
    with torch.no_grad():
        z = source.model.write(rows, a)

        def scores(v):
            return net.joint(reader.cached(net.corners(v))) / scale

        probe = z[torch.linspace(0, len(z) - 1, 4).long()]
        raw = reader.full(net.corners(probe))
        ref = scores(probe)
        checks = [
            (raw - reader.cached(net.corners(probe))).abs().max(),
            (net.joint(raw) / scale - ref).abs().max(),
        ]
        for mask in ([0, 1], [1, 0], [0, 0]):
            checks.append(scores(probe * probe.new_tensor(mask)).abs().max())
        checks.append((scores(probe) - ref).abs().max())
        checks = torch.stack(checks)
        print(name, checks, flush=True)
        assert checks.max() < 1e-8
        setup = perf_counter() - start
        start = perf_counter()
        main = torch.cat([scores(v) for v in z.split(128)])
        times = [perf_counter() - start]
        start = perf_counter()
        off = torch.cat([scores(v * z.new_tensor([1, 0]))[:, 3] for v in z.split(128)])
        times.extend([perf_counter() - start, 0.0])
        off_error = float(off.abs().max())
        assert off_error < 1e-8
        start = perf_counter()
        mixed = net.quadratic(z, h)[:, 3] / scale
        times.append(perf_counter() - start)
        start = perf_counter()
        fast = source.contract(rows, compact)
        times.append(perf_counter() - start)
        torch.testing.assert_close(fast, mixed, rtol=0, atol=1e-10)
        values = torch.stack(
            [main[:, 3], torch.zeros_like(off), main.roll(1, -1)[:, 3], mixed]
        )[:, idx]
        assert values.isfinite().all()
        assert (
            before.shape[0] == 6
            and before.shape[1] == reader.model.lm_head.weight.shape[0]
        )
        assert before.isfinite().all() and torch.equal(before, reader.ordinary())
    return {
        "input": np.array(source.SOURCE),
        "weights": np.array(source.LOCK),
        "backbone": np.array(name),
        "names": np.array(source.NAMES),
        "revision": np.array(MODELS[name][0]),
        "ids": np.array(MODELS[name][2]),
        "positions": np.array(reader.positions),
        "heads": np.array(reader.heads),
        "unique": np.array(len(rows)),
        "off_error": np.array(off_error),
        "checks": checks.numpy(),
        "scale": np.array(scale),
        "ordinary": np.array([6, 0]),
        "scores": values.reshape(4, 384, 9, 3).numpy(),
        "compact": compact.numpy(),
        "mixed": h.numpy(),
        "setup": np.array(setup),
        "seconds": np.array(times),
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    source.model.save(Path(sys.argv[3]), prepare(Path(sys.argv[1]), sys.argv[2]))

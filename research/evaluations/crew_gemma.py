"""Frozen EmbeddingGemma states from independent single-token sequences.

This exposes the input and residual operation of block 12's MLP. No BOS,
cross-symbol attention, sentence pooling, or dense embedding head is used.
Conventions follow llama.cpp src/models/gemma3.cpp and conversion/gemma.py.
"""

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import gguf
import numpy as np
import torch
from torch.nn import functional as F

WIDTH = 768
DIGEST = "0800cbac9c2064dde519420e75e512a83cb360de3ad5df176185dc69652fc515"


def _ids(tokens, symbols):
    # Compare bytes to avoid decoding non-text vocabulary pieces.
    if not symbols or not all(isinstance(s, str) and s for s in symbols):
        raise ValueError("Expected at least one nonempty vocabulary symbol")
    requested = [s.encode("utf8") for s in symbols]
    wanted = set(requested)
    found = {}
    for i, j in enumerate(tokens.data):
        key = tokens.parts[j].tobytes()
        if key in wanted:
            if key in found:
                raise ValueError("Ambiguous vocabulary symbol")
            found[key] = i
    if len(found) != len(wanted):
        raise ValueError("Expected exact individual vocabulary entries")
    return [found[k] for k in requested]


def _norm(x, scale, eps):
    # Gemma's 1 + weight offset is already incorporated by the GGUF converter.
    return F.rms_norm(x, (x.size(-1),), scale, eps)


def _attention(x, pre, value, out, post, eps):
    # Each sequence has one key. Its softmax weight is always one, independent
    # of the Q/K transforms or RoPE. All three query heads share that one V.
    v = F.linear(_norm(x, pre, eps), value)
    heads = x.shape[-1] // v.shape[-1]
    merged = torch.cat([v] * heads, dim=-1)
    return x + _norm(F.linear(merged, out), post, eps)


@dataclass(frozen=True)
class _Finish:
    pre: torch.Tensor
    gate: torch.Tensor
    up: torch.Tensor
    down: torch.Tensor
    post: torch.Tensor
    eps: float

    def __call__(self, x):
        z = _norm(x, self.pre, self.eps)
        g = F.gelu(F.linear(z, self.gate), approximate="tanh")
        mlp = F.linear(g * F.linear(z, self.up), self.down)
        return x + _norm(mlp, self.post, self.eps)


@torch.no_grad()
def load(symbols: list[str]) -> tuple[torch.Tensor, _Finish]:
    """Return [symbols, 768] fp32 states and a frozen input-differentiable MLP."""
    path = Path.home() / ".ollama" / "models" / "blobs" / ("sha256-" + DIGEST)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST:
            raise ValueError("EmbeddingGemma GGUF digest mismatch")
    reader = gguf.GGUFReader(path)
    tensors = {t.name: t for t in reader.tensors}
    fields = reader.fields
    eps = float(fields["gemma3.attention.layer_norm_rms_epsilon"].contents())

    def weight(name, rows=None):
        t = tensors[name + ".weight"]
        buf = t.data if rows is None else t.data[rows]
        # Own the materialized matrix independently of the mmap.
        return torch.from_numpy(
            np.array(gguf.dequantize(buf, t.tensor_type), dtype=np.float32, copy=True)
        )

    indices = _ids(fields["tokenizer.ggml.tokens"], symbols)
    x = weight("token_embd", indices) * math.sqrt(WIDTH)
    for i in range(12):
        prefix = f"blk.{i}."
        x = _attention(
            x,
            weight(prefix + "attn_norm"),
            weight(prefix + "attn_v"),
            weight(prefix + "attn_output"),
            weight(prefix + "post_attention_norm"),
            eps,
        )
        finish = _Finish(
            weight(prefix + "ffn_norm"),
            weight(prefix + "ffn_gate"),
            weight(prefix + "ffn_up"),
            weight(prefix + "ffn_down"),
            weight(prefix + "post_ffw_norm"),
            eps,
        )
        if i < 11:
            x = finish(x)
    return x, finish

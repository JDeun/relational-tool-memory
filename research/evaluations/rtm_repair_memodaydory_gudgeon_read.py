"""GUDGEON. Unsegmented causal prefixes and a shared layer-2 projection check."""

from pathlib import Path

import numpy as np
import torch
from rtm_repair_memodaydory_model import Dory

_OUT = "model.layers.2.mixer.out_proj"


def _tokens(tokenizer, prompts):
    """Use one full-text encoding per row. Mask by position, never by token ID."""
    ids = []
    for text in prompts:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Expected a nonempty full prompt")
        body = tokenizer.encode(text, add_special_tokens=False).ids
        if not body:
            raise ValueError("Prompt has no text tokens")
        ids.append(torch.tensor([1, *body], dtype=torch.long))
    lengths = torch.tensor([len(row) for row in ids], dtype=torch.long)
    tokens = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True)
    positions = torch.arange(tokens.size(1))
    mask = (positions > 0) & (positions < lengths[:, None])
    # Raw tokens including BOS and the actual padded row width.
    cost = torch.stack((lengths, torch.full_like(lengths, tokens.size(1))), dim=1)
    return tokens, mask, cost


def _prefix(net, tokens, dest):
    """Save the original BOS and all padded rows for the matched causal suffix."""
    h = net.w["model.embed_tokens.weight"][tokens]
    dest[0].copy_(h)
    for j in range(5):
        h = net.layer(h, j)
        if j in (0, 2, 4):
            dest[1 + j // 2].copy_(h)
    if not torch.isfinite(dest).all():
        raise ArithmeticError("Nonfinite GUDGEON prefix")


@torch.no_grad()
def extract(checkpoint, prompts, train):
    """Capture all four unedited levels. No training labels enter extraction."""
    from rtm_repair_memodaydory_duet_capture import load_native
    from tokenizers import Tokenizer

    if len(prompts) != 512:
        raise ValueError("Expected 512 full prompts")
    torch.set_num_threads(4)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    checkpoint = Path(checkpoint)
    net = load_native(checkpoint, prefill=True)
    emb = net.w["model.embed_tokens.weight"]
    if emb.device.type != "cpu" or emb.dtype != torch.float32 or emb.size(1) != 3072:
        raise ValueError("Expected CPU FP32 Dory")
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    tokens, mask, cost = _tokens(tokenizer, prompts)
    # Fill a single contiguous allocation instead of collecting a second full
    # copy of the entire panel for concatenation.
    features = np.empty((4, *tokens.shape, emb.size(1)), dtype=np.float32)
    dest = torch.from_numpy(features)
    for i in range(0, len(prompts), 8):
        _prefix(net, tokens[i : i + 8], dest[:, i : i + 8])
        print("completed prefix", i // 8, flush=True)
    return net, {"features": features, "mask": mask.numpy(), "cost": cost.numpy()}


class _Readout(Dory):
    """Tap the gated, grouped and scaled input to the native output projection."""

    def __init__(self, net, weight):
        super().__init__(net.c, net.w, net.gdp)
        self.weight = weight
        self.folded = None

    def linear(self, name, x):
        if name == _OUT:
            if self.folded is not None:
                raise RuntimeError("Repeated layer-2 projection")
            pooled = torch.bmm(self.weight, x)
            self.folded = torch.nn.functional.linear(pooled, self.w[name + ".weight"])
            bias = self.w.get(name + ".bias")
            if bias is not None:
                self.folded = self.folded + self.weight.sum(-1, keepdim=True) * bias
        return super().linear(name, x)


@torch.no_grad()
def suffix(net, x, weight):
    """Compare pooling after the full projection to projecting two pooled rows."""
    if (
        x.ndim != 3
        or x.dtype != torch.float32
        or x.device.type != "cpu"
        or weight.shape != (x.size(0), 2, x.size(1))
    ):
        raise ValueError("Expected CPU FP32 states and two token weight rows")
    weight = weight.to(x)
    tapped = _Readout(net, weight)
    residual = net.layer(x, 1)
    full = torch.bmm(weight, tapped.layer(residual, 2))
    if tapped.folded is None:
        raise ValueError("Expected layer-2 linear attention output")
    folded = torch.bmm(weight, residual) + tapped.folded
    if not (torch.isfinite(full).all() and torch.isfinite(folded).all()):
        raise ArithmeticError("Nonfinite GUDGEON readout")
    return full, folded

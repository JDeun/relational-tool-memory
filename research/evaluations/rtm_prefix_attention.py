"""Read two independent records at question tokens in the frozen residual stream."""

import math

import numpy as np
import torch
from torch.nn import functional as F


def read_weights(hidden, keys, active):
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        h = hidden.float()
        q = F.normalize(h, dim=-1)
        k = F.normalize(keys.float(), dim=-1)
        scores = torch.bmm(q, k.transpose(1, 2)) * math.sqrt(h.shape[-1])
        weights = scores.softmax(dim=-1)
        return (weights[..., 0] - weights[..., 1]).masked_fill(~active, 0)


def apply_memory(hidden, keys, value, active, scale=0.05):
    """Return the edited stream in its original dtype and signed FP32 attention."""
    if hidden.ndim != 3:
        raise ValueError("Expected a batch of token vectors")
    batch, length, dim = hidden.shape
    if (
        not dim
        or keys.shape != (batch, 2, dim)
        or value.shape != (dim,)
        or active.shape != (batch, length)
        or active.dtype != torch.bool
        or not all(t.is_floating_point() for t in (hidden, keys, value))
        or not math.isfinite(scale)
    ):
        raise ValueError("Invalid attention inputs")
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        h = hidden.float()
        margin = read_weights(h, keys, active)
        strength = scale * h.norm(dim=-1) * margin
        shift = strength.unsqueeze(-1) * F.normalize(value.float(), dim=0)
        edited = (h + shift).to(hidden.dtype)
        return torch.where(active.unsqueeze(-1), edited, hidden), margin


def links(text):
    """Match complete direct prompts without parsing delimiters inside diagnostics."""
    if set(text) != {"records", "devNotes", "prompts", "ids", "direct", "table"}:
        raise ValueError("Expected the blinded identifier text fields")
    records, prompts, ids, direct = (
        np.asarray(text[k]) for k in ("records", "prompts", "ids", "direct")
    )
    if (
        records.shape != (168,)
        or prompts.shape != (112,)
        or ids.shape != (112, 3)
        or ids.dtype.kind not in "iu"
        or ids.min() < 0
        or ids.max() >= len(records)
        or direct.shape != (224,)
        or len(set(records)) != len(records)
        or len(set(direct)) != len(direct)
    ):
        raise ValueError("Invalid blinded records or indices")

    def content(i):
        s = str(records[i])
        if not s.startswith("Text: ") or not s.endswith("\nMeaning:"):
            raise ValueError("Invalid isolated record")
        return s.removeprefix("Text: ").removesuffix("\nMeaning:")

    lookup = {}
    for prompt, (note, u, v) in zip(prompts, ids, strict=True):
        prefix = f"Problem: {content(note)}\n"
        if prompt != prefix + "Which error code, A or B?\nAnswer:":
            raise ValueError("Prompt does not match its note")
        for a, b in ((u, v), (v, u)):
            options = f"A. {content(a)}\nB. {content(b)}\nAnswer:"
            question = prefix + "Which error message fits?\n" + options
            if question in lookup:
                raise ValueError("Ambiguous prompt")
            lookup[question] = ((a, b), prefix)
    if lookup.keys() != set(direct):
        raise ValueError("Direct questions do not match the records")
    pairs, prefixes = zip(*(lookup[s] for s in direct), strict=True)
    return np.asarray(pairs, dtype=np.int64), np.asarray(prefixes, dtype=str)

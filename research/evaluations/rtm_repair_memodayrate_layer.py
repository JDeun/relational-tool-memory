"""Batched bilingual readout with a common stopping point and per-row decisions."""

from contextlib import nullcontext

import numpy as np
import rtm_repair_memodaythin_layer as layer
import torch


class _Decided(Exception):
    """All rows in this batch can stop at the middle readout."""


def _read(head, h, lang):
    z = (h - head.mean[lang]) / head.scale[lang]
    return (z * head.coef[lang]).sum(-1)


@torch.no_grad()
def infer(net, tok, heads, bank, obs, prob, indices, mode, device):
    """Return scores, middle scores, early flags and unpadded input lengths."""
    if mode not in ("direct", "late", "internal", "erased"):
        raise ValueError("Unknown readout mode")
    if mode != "direct" and bank is None:
        raise ValueError("Missing reference offsets")
    pairs = np.asarray(indices)
    if (
        pairs.ndim != 2
        or pairs.shape[1] != 2
        or not 1 <= len(pairs) <= 8
        or pairs.dtype.kind not in "iu"
        or (pairs < 0).any()
        or (pairs >= [64, 4]).any()
    ):
        raise ValueError("Expected one to eight valid policy and report pairs")
    prob = np.asarray(prob, dtype=np.float64)
    if prob.shape != (64,) or not ((0 <= prob) & (prob <= 1)).all():
        raise ValueError("Expected 64 source probabilities")
    policies = pairs[:, 0]
    p = prob[policies]
    # Match the single-row tie convention before choosing either report.
    source = ((p > 0.5) & (np.abs(p - 0.5) > 1e-12)).astype(np.int64)
    ids = [
        layer.prompt(tok, i, obs["questions"][i], obs["reports"][i, j, b])
        for (i, j), b in zip(pairs, source, strict=True)
    ]
    tokens = np.array([len(line) for line in ids], dtype=np.int64)
    internal = mode in ("internal", "erased")
    eligible = np.maximum(p, 1 - p) >= (0.70 if internal else 0.60)
    slot, col, allowed = torch.as_tensor(
        np.stack((policies, tokens - 1, eligible)), dtype=torch.long, device=device
    )
    lang = slot % 2
    mid = early = None
    wrote = False

    def inspect(h):
        nonlocal mid, early
        mid = _read(heads[0], h, lang)
        early = allowed.bool() & (mid.abs() >= 0.75)
        if early.all().item():
            raise _Decided

    def edit(module, args, kwargs):
        nonlocal wrote
        h = args[0] if args else kwargs["hidden_states"]
        if wrote or h.shape[:2] != (len(ids), tokens.max()):
            raise ValueError("Unexpected pre-readout batch")
        wrote = True
        row = torch.arange(len(ids), device=device)
        x = h[row, col]
        if at == middle:
            inspect(x.float())
        if early is None:
            raise ValueError("Missing middle readout")
        candidate = (x.float() + bank.shift[slot, None] * bank.unit[lang]).to(h.dtype)
        edited = torch.where(early[:, None], x, candidate)
        out = h.clone()
        out[row, col] = x if mode == "erased" else edited
        if args:
            return (out, *args[1:]), kwargs
        return args, {**kwargs, "hidden_states": out}

    _, middle, stop = layer.depth(net)
    at = stop - 1
    hook = nullcontext()
    if internal:
        hook = net.model.language_model.layers[at].register_forward_pre_hook(
            edit, with_kwargs=True
        )
    # On a very shallow backbone, the edit hook must first observe the
    # untouched input if both operations occur at the same block.
    observer = None if internal and at == middle else inspect
    try:
        with hook:
            z, _, _ = layer.early(net, ids, device, observer=observer)
    except _Decided:
        values = mid.cpu().numpy().astype(np.float64)
        return values.copy(), values, np.ones(len(ids), dtype=np.int64), tokens
    if mid is None or wrote != internal:
        raise ValueError("Missing readout hook")
    final = _read(heads[1], z, lang)
    if mode == "late":
        final = final.double() + bank.shift[slot]
    score = torch.where(early, mid, final)
    result = torch.stack((score, mid, early)).cpu().numpy()
    return (
        result[0].astype(np.float64),
        result[1].astype(np.float64),
        result[2].astype(np.int64),
        tokens,
    )

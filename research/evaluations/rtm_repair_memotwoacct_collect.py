"""Capture unedited, full-length decoder features for four public text spans."""

from numbers import Integral

import numpy as np


def encode(tok, parts):
    """Tokenize separately. Half-open spans include any leading BOS or newline."""
    parts = np.asarray(parts)
    if parts.ndim != 2 or parts.shape[1] != 4 or not len(parts):
        raise ValueError("Expected a nonempty four-column prompt panel")
    lines = []
    bounds = np.zeros((*parts.shape, 2), dtype=np.int64)
    for i, row in enumerate(parts):
        line = []
        for j, text in enumerate(row):
            if not isinstance(text, str):
                raise TypeError("Every prompt part must be text")
            start = len(line)
            if text:
                piece = ("\n" if start else "") + str(text)
                ids = list(tok(piece, add_special_tokens=start == 0).input_ids)
                if not ids or any(
                    not isinstance(t, Integral) or isinstance(t, bool) or t < 0
                    for t in ids
                ):
                    raise ValueError("Expected nonempty, nonnegative token IDs")
                line.extend(ids)
            bounds[i, j] = (start, len(line))
        if not row[-1]:
            raise ValueError("Missing final action or ordinary prompt")
        lines.append(line)
    tokens = np.full((len(lines), max(map(len, lines))), -1, dtype=np.int64)
    for i, line in enumerate(lines):
        tokens[i, : len(line)] = line
    return tokens, bounds


def _batches(lengths):
    by_length = {}
    for i, length in enumerate(lengths):
        by_length.setdefault(int(length), []).append(i)
    for length, indices in by_length.items():
        for start in range(0, len(indices), 8):
            yield length, indices[start : start + 8]


def _read(net, block, ids, spans, keep):
    import torch

    saved = []

    def capture(module, args, kwargs):
        x = args[0] if args else kwargs.get("hidden_states", kwargs.get("input"))
        if (
            saved
            or not torch.is_tensor(x)
            or x.ndim != 3
            or x.shape[:2] != ids.shape
            or not x.shape[2]
            or not x.is_floating_point()
        ):
            raise ValueError("Expected a single full-length decoder input")
        hidden = x.detach().float()
        positions = torch.arange(ids.shape[1], device=x.device)[None]
        pooled = []
        for limits in spans.unbind(1):
            start, end = limits.split(1, dim=-1)
            mask = (positions >= start) & (positions < end)
            total = (hidden * mask[..., None]).sum(1)
            pooled.append(total / (end - start).clamp_min(1))
        # Copy the last position too, before any downstream in-place edits.
        saved.append(torch.stack((*pooled, hidden[:, -1]), dim=1))

    with block.register_forward_pre_hook(capture, with_kwargs=True):
        out = net(input_ids=ids, use_cache=False, logits_to_keep=keep)
    logits = out.logits
    if (
        len(saved) != 1
        or logits.ndim != 3
        or logits.shape[:2] != (len(ids), keep)
        or logits.shape[2] == 0
        or not torch.isfinite(logits[:, -1]).all()
    ):
        raise ValueError("Missing decoder input or invalid vocabulary output")
    return saved[0].cpu().numpy(), logits[:, -1].argmax(-1).cpu().numpy()


def collect(net, tok, parts, device):
    """Read a frozen causal LM with no padding or assistant continuation."""
    import torch

    if net.training or any(p.requires_grad for p in net.parameters()):
        raise ValueError("Expected an evaluation-mode frozen backbone")
    tokens, bounds = encode(tok, parts)
    text = net.model.language_model
    layers = text.layers
    depth = len(layers) // 3
    block = layers[depth]
    # Some Gemma releases restrict shared-KV queries to logits_to_keep.
    shared = getattr(text, "first_kv_shared_layer_idx", len(layers))
    top = np.empty(len(tokens), dtype=np.int64)
    means = last = None
    with torch.no_grad():
        for length, rows in _batches(bounds[:, -1, 1]):
            ids = torch.as_tensor(tokens[rows, :length], device=device)
            spans = torch.as_tensor(bounds[rows], device=device)
            keep = length if shared is not None and depth >= shared else 1
            features, predicted = _read(net, block, ids, spans, keep)
            if not np.isfinite(features).all():
                raise ValueError("Nonfinite decoder features")
            if means is None:
                width = features.shape[-1]
                means = np.empty((len(tokens), 4, width), dtype=np.float32)
                last = np.empty((len(tokens), width), dtype=np.float32)
            means[rows], last[rows], top[rows] = (
                features[:, :4],
                features[:, 4],
                predicted,
            )
    return {
        "means": means,
        "last": last,
        "top": top,
        "tokens": tokens,
        "bounds": bounds,
        "depth": np.asarray(depth, dtype=np.int64),
    }

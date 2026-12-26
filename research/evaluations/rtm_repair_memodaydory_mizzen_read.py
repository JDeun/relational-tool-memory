"""MIZZEN. Fit single-command views using only deduplicated unary observations."""

from pathlib import Path

import numpy as np
import torch

# Prefix index, followed by which of the span's mean and last token to retain.
_VIEWS = ((-1, 0, 2), (0, 0, 2), (2, 0, 2), (4, 0, 2), (0, 0, 1), (0, 1, 2))


def _layout(prompts, unary, n=512, unique=128):
    labels = np.asarray(unary)
    if (
        len(prompts) != 2 * n
        or labels.shape != (n, 2)
        or labels.dtype.kind not in "biu"
        or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError("Expected training unary observations only")
    pieces = {}
    lookup = np.empty((2 * n, 2), dtype=np.int64)
    targets = np.full(unique, -1, dtype=np.int64)
    for i, pair in enumerate(prompts):
        if len(pair) != 2:
            raise ValueError("Expected A and B")
        for j, part in enumerate(pair):
            if len(part) != 4 or not all(isinstance(s, str) and s for s in part):
                raise ValueError("Expected four text segments")
            k = pieces.setdefault(tuple(part), len(pieces))
            if i < n:
                if k >= unique or targets[k] not in (-1, labels[i, j]):
                    raise ValueError("Conflicting or extra training piece")
                targets[k] = labels[i, j]
            elif k < unique:
                raise ValueError("Split overlap or incomplete training panel")
            lookup[i, j] = k
    if len(pieces) != 2 * unique or set(targets) != {0, 1}:
        raise ValueError("Incomplete command inventory")
    return list(pieces), lookup, torch.from_numpy(2 * targets - 1).double()


def _pool(h, spans):
    # [piece, (body, correction), (mean, last), width]. Padding and headers
    # have no pooled locations, but causal prefix layers see the full text.
    return torch.stack(
        [
            torch.stack([row[a:b].mean(0), row[b - 1], row[b:c].mean(0), row[c - 1]])
            for row, (a, b, c) in zip(h, spans, strict=True)
        ]
    ).reshape(len(spans), 2, 2, h.size(-1))


def _batch(net, tokenizer, parts):
    ids, spans = [], []
    for part in parts:
        marker, header, body, correction = [
            tokenizer.encode(s, add_special_tokens=False).ids for s in part
        ]
        if not all((marker, header, body, correction)):
            raise ValueError("Empty token segment")
        start = 1 + len(marker) + len(header)
        stop = start + len(body)
        spans.append((start, stop, stop + len(correction)))
        ids.append(torch.tensor([1] + marker + header + body + correction))
    tokens = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True)
    h = net.w["model.embed_tokens.weight"][tokens]
    features = {-1: _pool(h, spans)}
    for layer in range(5):
        h = net.layer(h, layer)
        if layer in (0, 2, 4):
            features[layer] = _pool(h, spans)
    # True length (including BOS), padded length, body and correction lengths.
    cost = np.asarray(
        [(c, tokens.size(1), b - a, c - b) for a, b, c in spans], dtype=np.int64
    )
    return features, cost


def _predict(x, y):
    # No validation-validation kernel is needed for out-of-sample prediction.
    rows = x.flatten(2).double()
    lengths = rows.norm(dim=-1, keepdim=True)
    unit = rows / torch.where(lengths > 0, lengths, 1.0)
    n = len(y)
    body, correction = unit.unbind(1)
    gram = (1 + body @ body[:n].T) * (1 + correction @ correction[:n].T) / 4
    alpha = torch.linalg.solve(gram[:n] + 0.1 * torch.eye(n, dtype=gram.dtype), y)
    return (gram @ alpha).clamp(-1, 1).float()


def _basis(last, y):
    train = last[: len(y)].double()
    delta = train[y > 0].mean(0) - train[y < 0].mean(0)
    length = delta.norm()
    if not torch.isfinite(length) or length <= 0:
        raise ValueError("Missing command direction")
    return train.mean(0).float(), (
        delta / length * (0.5 * train.norm(dim=-1).mean())
    ).float()


def write(net, center, direction, g):
    """Place four relation markers after layer zero, then execute layers 1 and 2."""
    if (
        center.ndim != 1
        or direction.shape != center.shape
        or g.ndim != 2
        or g.shape[1] != 4
    ):
        raise ValueError("Expected four marker strengths")
    x = center + g.to(center).unsqueeze(-1) * direction
    return net.layer(net.layer(x, 1), 2)


@torch.inference_mode()
def extract(checkpoint, prompts, train):
    from rtm_repair_memodaydory_duet_capture import load_native
    from tokenizers import Tokenizer

    parts, lookup, y = _layout(prompts, train["unary"])
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    checkpoint = Path(checkpoint)
    net = load_native(checkpoint, prefill=True)
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    emb = net.w["model.embed_tokens.weight"]
    if emb.device.type != "cpu" or emb.dtype != torch.float32 or emb.shape[-1] != 3072:
        raise ValueError("Expected native CPU FP32 Dory prefix")
    blocks = []
    costs = []
    for i in range(0, len(parts), 8):
        block, cost = _batch(net, tokenizer, parts[i : i + 8])
        blocks.append(block)
        costs.append(cost)
        print("completed prefix", i // 8, flush=True)
    tables = {l: torch.cat([block[l] for block in blocks]) for l in (-1, 0, 2, 4)}
    if not all(torch.isfinite(t).all() for t in tables.values()):
        raise ArithmeticError("Nonfinite native prefix")
    scores = torch.stack(
        [_predict(tables[l][:, :, a:b], y) for l, a, b in _VIEWS], dim=1
    )
    center, direction = _basis(tables[0][:, 1, 1], y)
    cache = {
        "views": scores.numpy()[lookup],
        "cost": np.concatenate(costs),
        "center": center.numpy(),
        "direction": direction.numpy(),
    }
    if not all(np.isfinite(v).all() for v in cache.values()):
        raise ArithmeticError("Nonfinite unary readout")
    return net, cache

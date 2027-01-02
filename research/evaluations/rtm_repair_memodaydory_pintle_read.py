"""PINTLE. Independent, deduplicated command, policy and correction prefixes."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


def _split(rows, localized=16):
    """Index by role as well as text. No labels or tool outcomes enter the keys."""
    if len(rows) != 16 * localized:
        raise ValueError("Expected a full set of command combinations")
    inventory = defaultdict(set)
    index = {}
    lookup = np.empty((len(rows), 3), dtype=np.int64)
    for i, row in enumerate(rows):
        if (
            not isinstance(row, (tuple, list))
            or len(row) != 4
            or not all(isinstance(s, str) and s.strip() for s in row)
        ):
            raise ValueError("Need a device and three non-empty fragments")
        name, *fragments = row
        inventory[name].add(tuple(fragments))
        for role, text in enumerate(fragments):
            key = (name, role, text)
            lookup[i, role] = index.setdefault(key, len(index))
    if len(inventory) != localized:
        raise ValueError("Wrong number of localized devices")
    for values in inventory.values():
        counts = tuple(len(set(column)) for column in zip(*values, strict=True))
        if len(values) != 16 or counts != (2, 2, 4):
            raise ValueError("Incomplete verb, policy or correction combinations")
    keys = list(index)
    if len(keys) != 8 * localized or any(
        keys[lookup[i, j]] != (row[0], j, row[j + 1])
        for i, row in enumerate(rows)
        for j in range(3)
    ):
        raise ValueError("Inconsistent fragment lookup")
    return keys, lookup


def _layout(prompts, localized=16):
    mid = 16 * localized
    first, left = _split(prompts[:mid], localized)
    second, right = _split(prompts[mid:], localized)
    if {k[0] for k in first} & {k[0] for k in second}:
        raise ValueError("Repeated device name across splits")
    if {k[1:] for k in first} & {k[1:] for k in second}:
        raise ValueError("Repeated same-role fragment across splits")
    return first + second, np.concatenate((left, right + len(first)))


def _pool(h, spans):
    return torch.stack(
        [
            torch.cat((row[start:end].mean(0), row[end - 1]))
            for row, (start, end) in zip(h, spans, strict=True)
        ]
    )


def _batch(net, tokenizer, keys):
    ids, spans = [], []
    for name, _, text in keys:
        prefix = tokenizer.encode(name, add_special_tokens=False).ids
        fragment = tokenizer.encode(text, add_special_tokens=False).ids
        if not prefix or not fragment:
            raise ValueError("Empty token segment")
        seq = [1] + prefix + fragment
        ids.append(torch.tensor(seq, dtype=torch.long))
        spans.append((1 + len(prefix), len(seq)))
    tokens = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True)
    h = net.w["model.embed_tokens.weight"][tokens]
    levels = [_pool(h, spans)]
    for j in range(5):
        h = net.layer(h, j)
        if j in (0, 2, 4):
            levels.append(_pool(h, spans))
    # True length including BOS, padded length, name length, fragment length.
    cost = np.asarray(
        [(b, tokens.size(1), a - 1, b - a) for a, b in spans], dtype=np.int64
    )
    return torch.stack(levels), cost


@torch.inference_mode()
def extract(checkpoint, prompts, train):
    """Return the pinned net and raw features only. Training labels are unused."""
    from rtm_repair_memodaydory_duet_capture import load_native
    from tokenizers import Tokenizer

    keys, lookup = _layout(prompts)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    checkpoint = Path(checkpoint)
    net = load_native(checkpoint, prefill=True)
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    emb = net.w["model.embed_tokens.weight"]
    if emb.device.type != "cpu" or emb.dtype != torch.float32 or emb.shape[-1] != 3072:
        raise ValueError("Expected native CPU FP32 Dory prefix")
    batches = []
    counters = []
    for i in range(0, len(keys), 8):
        h, cost = _batch(net, tokenizer, keys[i : i + 8])
        batches.append(h)
        counters.append(cost)
        print("completed prefix", i // 8, flush=True)
    features = torch.cat(batches, dim=1).numpy()
    if (
        features.shape != (4, 256, 6144)
        or features.dtype != np.float32
        or not np.isfinite(features).all()
    ):
        raise ArithmeticError("Invalid PINTLE prefix")
    return net, {
        "features": features,
        "lookup": lookup,
        "cost": np.concatenate(counters),
    }

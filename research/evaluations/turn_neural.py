"""Causal Qwen3 prefix and the four interventions at the 19th MLP."""

from dataclasses import dataclass

import numpy as np
import rtm_qwen3_stream as qwen
import torch
from turn_candidates import words


def norm(x):
    return np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-7)


def unit(x):
    return x / norm(x)


@dataclass
class View:
    roles: np.ndarray
    contexts: list
    ends: np.ndarray


def tokenize(tok, d):
    seq, positions, ends = [], [], []
    for role, text in d.turns:
        prefix = role.title() + ": "
        rec = tok(
            prefix + text + "\n", add_special_tokens=False, return_offsets_mapping=True
        )
        offsets = rec["offset_mapping"]
        positions.append(
            [
                len(seq)
                + max(
                    i
                    for i, (l, h) in enumerate(offsets)
                    if l < b + len(prefix) and h > a + len(prefix)
                )
                for a, b in words(text)
            ]
        )
        seq.extend(rec["input_ids"])
        ends.append(len(seq) - 1)
    contexts = []
    for j in d.users:
        last = positions[j - 1] if j > 0 and d.turns[j - 1][0] == "SYSTEM" else []
        contexts.append(last + positions[j])
    return seq, contexts, [ends[j] for j in d.users]


@torch.no_grad()
def encode(tag, dialogs):
    cfg, tok, tensors = qwen.load(tag)
    seq = []
    index = {}
    for d in dialogs:
        for f in d.fields:
            if f not in index:
                index[f] = len(seq)
                seq.append(
                    tok.encode(
                        f.description + "\nField: " + f.name.replace("_", " "),
                        add_special_tokens=False,
                    )
                )
    start = len(seq)
    locations = []
    for d in dialogs:
        row, contexts, ends = tokenize(tok, d)
        seq.append(row)
        locations.append((contexts, ends))
    lengths = [len(s) for s in seq]
    assert min(lengths) > 0 and max(lengths) < cfg.max_position_embeddings
    ids, back = np.unique([v for s in seq for v in s], return_inverse=True)
    table = qwen.weight(tensors["token_embd.weight"], ids)
    order = sorted(range(len(seq)), key=lengths.__getitem__)
    parts = []
    offsets = np.cumsum([0] + lengths)
    for j in range(0, len(seq), 4):
        select = order[j : j + 4]
        parts.append(
            (
                select,
                torch.nn.utils.rnn.pad_sequence(
                    [table[back[offsets[k] : offsets[k + 1]]] for k in select],
                    batch_first=True,
                ),
            )
        )
    rotary = qwen.Qwen3RotaryEmbedding(cfg)
    for i in range(19):
        layer = qwen.block(cfg, tensors, i)
        for j, (select, x) in enumerate(parts):
            pos = torch.arange(x.shape[1])[None]
            rot = rotary(x, pos)
            if i == 18:
                out = (
                    x
                    + layer.self_attn(
                        layer.input_layernorm(x),
                        position_embeddings=rot,
                        attention_mask=None,
                    )[0]
                )
            else:
                out = layer(
                    x,
                    position_embeddings=rot,
                    attention_mask=None,
                    position_ids=pos,
                    use_cache=False,
                )
            parts[j] = (select, out)
    rows = {
        k: x[b, : lengths[k]].numpy()
        for select, x in parts
        for b, k in enumerate(select)
    }
    views = []
    for j, (d, (words_at, ends)) in enumerate(zip(dialogs, locations, strict=True)):
        row = rows[start + j]
        views.append(
            View(
                np.stack([rows[index[f]][-1] for f in d.fields]),
                [row[a] for a in words_at],
                row[ends],
            )
        )
    return (
        views,
        layer,
        {
            "fields": start,
            "schema_tokens": sum(lengths[:start]),
            "dialogue_tokens": sum(lengths[start:]),
            "weights": qwen.DIGEST[tag],
        },
    )


@torch.no_grad()
def intervene(layer, z, role, proposal, confidence):
    """Late has exactly the same additive displacement without changing the MLP."""
    delta = 0.25 * norm(z) * unit(unit(role) + confidence[:, None] * unit(proposal))

    def apply(x):
        return qwen.finish(torch.from_numpy(x), layer).numpy()

    base = apply(z)
    return {
        "zero": base,
        "inside": apply(z + delta),
        "reverse": apply(z - delta),
        "late": base + delta,
    }

"""QUAY. The only input to this phase is a list of segmented prompts.
Keep model tensors, activations and moment statistics on the GB10.
"""

import json
import math

import torch
from rtm_repair_memodaydory_ferry_capture import _encode, _general, _load, _pad
from torch.nn import functional as F

FIVE = "model.layers.5."
SIX = "model.layers.6."
SEVEN = "model.layers.7."


def segments(tok, rows):
    if len(rows) != 224:
        raise ValueError("Expected 224 new instructions")
    ids = []
    positions = []
    for parts in rows:
        if type(parts) is not list or len(parts) != 3:
            raise ValueError("Missing prompt segment")
        marker, body, tail = (_encode(tok, s) for s in parts)
        if len(tail) < 4 or len(body) < 2:
            raise ValueError("Causal span too short")
        ids.append([1] + marker + body + tail)
        positions.append([len(marker), len(marker) + len(body), len(ids[-1]) - 1])
    if len(set(map(tuple, ids))) != len(rows):
        raise ValueError("Duplicate prompt")
    batch, lengths = _pad(ids)
    return batch, torch.tensor(positions), lengths


def take(net, key, x, rows):
    w = net.w[key + ".weight"][rows]
    b = net.w.get(key + ".bias")
    return F.linear(x, w, None if b is None else b[rows])


def route(net, h4, slots):
    # Three query heads share the first key and value. Key and query stay fixed.
    n, t, h = h4.shape
    d = net.c["head_dim"]
    if (
        net.c["num_attention_heads"] // net.c["num_key_value_heads"] != 3
        or d != 128
        or h != 3072
    ):
        raise ValueError("Wrong layer 5 head layout")
    x = net.norm(h4) * net.w[FIVE + "norm.weight"]

    def project(tag, count):
        return take(net, FIVE + "mixer." + tag + "_proj", x, slice(count)).double()

    q = project("q", 3 * d).view(n, t, 3, d).transpose(1, 2)
    k = project("k", d)
    v = project("v", 4)
    future = torch.ones((t, t), dtype=torch.bool).triu(1)
    weights = (
        (q @ k[:, None].transpose(-1, -2) / math.sqrt(d))
        .masked_fill(future, -torch.inf)
        .softmax(-1)
    )
    slots = slots[:, :2]
    return weights.gather(-1, slots[:, None, None, :].expand(-1, 3, t, -1)).transpose(
        1, 2
    ), v


def matrix(net, prefix, rows):
    key = prefix + ".weight"
    w = net.w[key].index_select(0, rows)
    b = net.w.get(prefix + ".bias")
    return w.double(), (
        torch.zeros(len(rows)) if b is None else b.index_select(0, rows)
    ).double()


def fixed(net, select):
    c = net.c
    d = c["head_dim"]
    if (
        c["linear_num_householder"],
        c["linear_key_head_dim"],
        c["linear_value_head_dim"],
    ) != (3, 64, 32):
        raise ValueError("Wrong GDP layout")
    qdim = 64 * c["linear_num_key_heads"]
    vdim = 32 * c["linear_num_value_heads"]
    rows = (torch.arange(3)[:, None] * d + torch.arange(4)).flatten()
    up, bias = matrix(net, SIX + "mixer.up_proj", select)
    kernel = net.w[SEVEN + "mixer.conv1d.weight"][:, 0]
    indexes = torch.arange(16)
    spec = [
        ("q", indexes, 3 * (vdim + qdim)),
        ("k", indexes + 2 * qdim, 3 * vdim),
        ("v", indexes + 2 * vdim, 0),
    ]
    bank = []
    biases = []
    taps = []
    for kind, channel, offset in spec:
        w, b = matrix(net, SEVEN + "mixer." + kind + "_proj", channel)
        bank.append(w)
        biases.append(b)
        taps.append(kernel[channel + offset])
    taps = torch.cat(taps).double()
    if taps.shape != (48, 4):
        raise ValueError("Wrong convolution width")
    return {
        "eps": torch.tensor(c["rms_norm_eps"], dtype=torch.float64),
        "basis5": net.w[FIVE + "mixer.o_proj.weight"][:, rows].double(),
        "up6": up * net.w[SIX + "norm.weight"].double(),
        "bias6": bias,
        "select": select,
        "basis6": net.w[SIX + "mixer.down_proj.weight"][:, select].double(),
        "proj7": torch.cat(bank) * net.w[SEVEN + "norm.weight"].double(),
        "bias7": torch.cat(biases),
        "taps": taps,
    }


def through(net, batch, pos, moment):
    h = F.embedding(batch, net.w["model.embed_tokens.weight"])
    for j in range(5):
        h = net.layer(h, j)
    weights, values = route(net, h, pos)
    h5 = net.layer(h, 5)
    if moment is not None:
        valid = torch.arange(batch.shape[1])[None] <= pos[:, 2, None]
        x = net.norm(h5) * net.w[SIX + "norm.weight"]
        pre = net.linear(SIX + "mixer.up_proj", x[valid]).double()
        moment.append(
            (
                pre.sum(0),
                pre.square().sum(0),
                len(pre),
                values[valid].square().mean(1).sum(),
            )
        )
    h6 = net.layer(h5, 6)
    return {"base5": h5, "base6": h6, "weights": weights}


@torch.no_grad()
def capture(src, dest, save):
    from tokenizers import Tokenizer

    path = dest.parent / "checkpoint"
    inp = json.loads((src / "prompts.json").read_text())
    if set(inp) != {"segments", "general"} or len(inp["general"]) != 8:
        raise ValueError("Invalid prompts")
    net = _load(path)
    batch, pos, lengths = segments(
        Tokenizer.from_file(str(path / "tokenizer.json")), inp["segments"]
    )
    chunks = []
    mom = []
    for i in range(0, len(batch), 8):
        j = slice(i, i + 8)
        chunks.append(through(net, batch[j], pos[j], mom if i < 112 else None))
        print("completed batch", i // 8, flush=True)
    s, ss, n, value = map(sum, zip(*mom, strict=True))
    sd = (ss / n - (s / n).square()).clamp_min(0).sqrt()
    norms = net.w[SIX + "mixer.down_proj.weight"].double().norm(dim=0)
    select = (sd * norms).argsort(descending=True, stable=True)[:32]
    arrays = fixed(net, select)
    arrays.update({k: torch.cat([x[k] for x in chunks]) for k in chunks[0]})
    arrays.update(
        {
            "positions": pos,
            "lengths": lengths,
            "scale": (value / n).sqrt(),
            "generalIdentity": _general(
                net, Tokenizer.from_file(str(path / "tokenizer.json")), inp["general"]
            ),
        }
    )
    save(
        dest,
        "capture",
        src,
        ["prompts.json"],
        {k: x.numpy() for k, x in arrays.items()},
    )

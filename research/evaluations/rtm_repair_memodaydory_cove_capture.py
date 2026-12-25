"""COVE. One value write, full layer 6, and two reads of a layer 7 GDP head.

The FP32 base network is frozen. A marker write is projected through the
three query heads sharing key/value head zero. Recompute the full MLP and
all channels needed by the first value head for every sign. Two FP64
implementations share these projections, but only one materializes the
recurrent state. No model, state matrix or token trace leaves this phase.
"""

import json
import math

import rtm_repair_memodaydory_ferry_native as gdp
import torch
from rtm_repair_memodaydory_ferry_capture import _encode, _general, _load, _pad
from rtm_repair_memodaydory_quay_capture import FIVE, route
from torch.nn import functional as F

_SIGNS = (-1, 0, 1)
_CHANGES = ("qChanges", "kChanges", "bodyTokens", "stateChanges")
_N = 192
_TRAIN = 96
_BATCH = 8


def segments(tok, rows):
    if type(rows) is not list or len(rows) != _N:
        raise ValueError("Expected 192 instructions")
    ids = []
    positions = []
    for parts in rows:
        if type(parts) is not list or len(parts) != 3:
            raise ValueError("Expected marker, instruction, question")
        marker, body, tail = (_encode(tok, x) for x in parts)
        sequence = [1] + marker + body + tail
        ids.append(sequence)
        positions.append([len(marker), len(marker) + len(body), len(sequence) - 1])
    batch, lengths = _pad(ids)
    return batch, torch.tensor(positions), lengths


def _prefix(net, batch, pos):
    x = F.embedding(batch, net.w["model.embed_tokens.weight"])
    for j in range(5):
        x = net.layer(x, j)
    attention, values = route(net, x, pos)
    # First source position is the end of the marker. Ignore the late slot.
    return net.layer(x, 5), attention[..., 0].contiguous(), values


def _write(net, h5, attention, scale):
    # In GQA the one value update feeds all three query heads, each
    # weighted by its own causal attention to the marker. O bias cancels.
    d = net.c["head_dim"]
    cols = (d * torch.arange(3)[:, None] + torch.arange(4)).flatten()
    basis = net.w[FIVE + "mixer.o_proj.weight"].index_select(1, cols).double()
    dv = 4 * scale * attention.new_tensor([1, -1, 1, -1])
    coeff = (attention[..., None] * dv).flatten(-2)
    return (coeff @ basis.T).to(h5.dtype)


def _dense(q, k, v, log_g, beta, ends):
    """Return the state at each endpoint, right after its third update."""
    n, _, d = q.shape
    state = q.new_zeros((n, d, v.shape[-1]))
    saved = q.new_zeros((n, 2, d, v.shape[-1]))
    for t in range(int(ends.max()) + 1):
        state = gdp._step(state, k[:, t], v[:, t], log_g[:, t], beta[:, t])
        rows, slots = torch.where(ends == t)
        saved[rows, slots] = state[rows]
    query = q[torch.arange(n)[:, None], ends]
    read = (query[..., None] * saved).sum(-2) / math.sqrt(d)
    return read.flatten(1), saved


def _folded(q, k, v, log_g, beta, ends):
    """Reverse both endpoint queries, including all additive innovations."""
    n, _, d = q.shape
    r = q.new_zeros((n, 2, d))
    out = q.new_zeros((n, 2, v.shape[-1]))
    for t in range(int(ends.max()), -1, -1):
        r = torch.where((ends == t)[..., None], q[:, t, None, :], r)
        for j in (2, 1, 0):
            key = k[:, t, j, None, :]
            weight = beta[:, t, j, None, None] * (r * key).sum(-1, keepdim=True)
            out = out + weight * v[:, t, j, None, :]
            r = r - weight * key
        r = r * log_g[:, t, None, None].exp()
    return (out / math.sqrt(d)).flatten(1)


def _head(net, x, pos):
    h6 = net.layer(x, 6)
    q, k, v, log_g, beta = gdp._project(net, h6)
    q, k = gdp._unit(q), gdp._unit(k)
    ends = pos[:, 1:]
    read, states = _dense(q, k, v, log_g, beta, ends)
    folded = _folded(q, k, v, log_g, beta, ends)
    return {
        "h6": h6,
        "q": q,
        "k": k,
        "states": states,
        "read": read,
        "folded": folded,
    }


def _body_text(h5, h6, pos, mask):
    row = torch.arange(len(pos))
    size = mask.sum(1, keepdim=True)
    text = []
    for h in (h5, h6):
        z = h.double()
        text.extend(((z * mask[..., None]).sum(1) / size, z[row, pos[:, 1]]))
    return torch.stack(text, 1)


def _changed(x, y):
    return (x - y).abs().flatten(2).amax(-1) > 1e-10


def _compare(arms, mask):
    base = arms[0]
    totals = []
    for sign in (-1, 1):
        path = arms[sign]
        q = (mask & _changed(path["q"], base["q"])).sum()
        k = (mask & _changed(path["k"], base["k"])).sum()
        changed = _changed(path["states"], base["states"])[:, 1].sum()
        totals.append(torch.stack((q, k, mask.sum(), changed)))
    return torch.stack(totals, 1)


def _triple(net, h5, attention, pos, scale, *, replay):
    axis = torch.arange(h5.shape[1])[None]
    mask = (axis > pos[:, 0, None]) & (axis <= pos[:, 1, None])
    shift = _write(net, h5, attention, scale)
    positive = h5 + shift
    arms = {
        1: _head(net, positive, pos),
        0: _head(net, h5, pos),
        -1: _head(net, h5 - shift, pos),
    }
    summary = {
        "text": _body_text(h5, arms[0]["h6"], pos, mask),
        "read": torch.stack([arms[s]["read"] for s in _SIGNS], 1),
        "folded": torch.stack([arms[s]["folded"] for s in _SIGNS], 1),
        "counts": _compare(arms, mask),
    }
    if replay:
        restored = h5 + _write(net, h5, attention, scale)
        again = _head(net, restored, pos)
        summary["replay"] = torch.tensor(
            torch.equal(positive, restored)
            and all(torch.equal(again[k], first) for k, first in arms[1].items())
        )
    return summary


@torch.inference_mode()
def _collect(net, batch, pos):
    # Keep training prefixes only until the calibration is fixed. Validation
    # never contributes to the scale and its batches are discarded immediately.
    training = {}
    energy = torch.zeros((), dtype=torch.float64)
    size = 0
    for i in range(0, _TRAIN, _BATCH):
        j = slice(i, i + _BATCH)
        h5, attention, values = _prefix(net, batch[j], pos[j])
        training[i] = (h5, attention)
        valid = torch.arange(batch.shape[1])[None] <= pos[j, 2, None]
        observed = values[valid]
        energy += observed.square().sum()
        size += observed.numel()
    scale = (energy / size).sqrt()
    if not torch.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid train-only value RMS")
    chunks = []
    for i in range(0, _N, _BATCH):
        j = slice(i, i + _BATCH)
        if i < _TRAIN:
            h5, attention = training.pop(i)
        else:
            h5, attention, _ = _prefix(net, batch[j], pos[j])
        chunks.append(_triple(net, h5, attention, pos[j], scale, replay=i == 0))
        print("completed batch", i // _BATCH, flush=True)
    result = {
        k: torch.cat([chunk[k] for chunk in chunks]) for k in ("text", "read", "folded")
    }
    counts = torch.stack([chunk["counts"] for chunk in chunks]).sum(0)
    result.update(zip(_CHANGES, counts.unbind(0), strict=True))
    result.update({"scale": scale, "replay": chunks[0]["replay"]})
    return result


@torch.inference_mode()
def capture(src, dest, save):
    from tokenizers import Tokenizer

    inp = json.loads((src / "prompts.json").read_text())
    if (
        type(inp) is not dict
        or set(inp) != {"segments", "general"}
        or type(inp["general"]) is not list
        or len(inp["general"]) != 8
    ):
        raise ValueError("Expected segmented prompts and eight controls")
    path = dest.parent / "checkpoint"
    net = _load(path)
    if net.c["layer_types"][5:8] != ["full_attention", "mlp", "linear_attention"]:
        raise ValueError("Wrong Dory layer layout")
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    batch, pos, lengths = segments(tok, inp["segments"])
    result = _collect(net, batch, pos)
    result["lengths"] = lengths
    result["generalIdentity"] = _general(net, tok, inp["general"]).all()
    if (
        result["text"].shape != (_N, 4, 3072)
        or any(result[k].shape != (_N, 3, 64) for k in ("read", "folded"))
        or any(not torch.isfinite(x).all() for x in result.values())
    ):
        raise ValueError("Invalid COVE capture")
    save(
        dest,
        "capture",
        src,
        ["prompts.json"],
        {k: x.numpy() for k, x in result.items()},
    )

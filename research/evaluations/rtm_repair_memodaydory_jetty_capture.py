"""JETTY. Write one clause hypothesis into one actual Dory GDP value head.

The first six layers and layer 6 output are shared. Three native updates per
token use a fixed or residual-dependent gate. A separate causal expansion
keeps past innovations instead of a running state; it reconstructs matrices
only at the two requested endpoints to audit equivalence. No token traces,
states or model parameters are persisted here.
"""

import json
import math
from itertools import product

import rtm_repair_memodaydory_ferry_native as gdp
import torch
from rtm_repair_memodaydory_ferry_capture import _encode, _general, _load, _pad, _prefix

_N = 192
_TRAIN = 96
_BATCH = 8
# (clause, sign, soft gate). The no-write path has no soft updates.
_BASE = (0, 0, False)
_WRITES = tuple(
    (clause, sign, soft)
    for soft, clause, sign in product((False, True), (0, 1), (-1, 1))
)
_MODES = (_BASE, *_WRITES)
_AUDITS = ("maxStateError", "maxReadError", "maxSuppressionChange")


def segments(tok, rows):
    if type(rows) is not list or len(rows) != _N:
        raise ValueError("Expected 192 segmented prompts")
    ids, positions = [], []
    for parts in rows:
        if type(parts) is not list or len(parts) != 4:
            raise ValueError("Expected marker, two clauses, and tail")
        marker, a, b, tail = (_encode(tok, s) for s in parts)
        if min(len(a), len(b)) < 2 or len(tail) < 4:
            raise ValueError("Expected at least two tokens per clause and four in tail")
        sequence = [1] + marker + a + b + tail
        end_a = len(marker) + len(a)
        ids.append(sequence)
        positions.append([len(marker), end_a, end_a + len(b), len(sequence) - 1])
    batch, lengths = _pad(ids)
    return batch, torch.tensor(positions), lengths


def _text(h5, h6, pos):
    time = torch.arange(h5.shape[1])[None, :]
    row = torch.arange(len(pos))
    out = []
    for j in (1, 2):
        mask = (time > pos[:, j - 1, None]) & (time <= pos[:, j, None])
        size = mask.sum(1, keepdim=True)
        parts = []
        for state in (h5, h6):
            z = state.double()
            parts.extend([(z * mask[..., None]).sum(1) / size, z[row, pos[:, j]]])
        out.append(torch.stack(parts, 1))
    return torch.stack(out, 1)


def _prepare(net, batch, pos):
    h5, h6 = _prefix(net, batch)
    q, k, v, log_g, beta = gdp._project(net, h6)
    return _text(h5, h6, pos), (gdp._unit(q), gdp._unit(k), v, log_g, beta)


def _dense(data, pos, scale, modes=_MODES):
    """Materialize states at the two clause ends and the last question token."""
    q, k, v, log_g, beta = data
    n, _, d = q.shape
    f = v.shape[-1]
    clause, sign, soft = zip(*modes, strict=True)
    write = pos[:, [j + 1 for j in clause]]
    use_soft = torch.tensor(soft)[None, :]
    direction = v.new_tensor([1, -1] * (f // 2))
    offset = 4 * scale * v.new_tensor(sign)[:, None] * direction
    state = q.new_zeros((n, len(modes), d, f))
    saved = q.new_empty((n, len(modes), 3, d, f))
    for t in range(int(pos[:, 3].max()) + 1):
        state *= log_g[:, t, None, None, None].exp()
        for j in range(3):
            value = v[:, t, j, None, :]
            if j == 2:
                value = value + (write == t)[..., None] * offset
            key = k[:, t, j, None, :, None]
            residual = value - (state * key).sum(-2)
            active = use_soft & ((write < t) | ((write == t) & (j == 2)))
            factor = torch.rsqrt(
                1 + residual.square().sum(-1, keepdim=True) / (f * scale.square())
            )
            residual = torch.where(active[..., None], residual * factor, residual)
            state += key * (beta[:, t, j, None, None] * residual).unsqueeze(-2)
        rows, slots = torch.where(pos[:, 1:] == t)
        saved[rows, :, slots] = state[rows]
    query = q[torch.arange(n)[:, None], pos[:, 2:]]
    y = (query[:, None, :, :, None] * saved[:, :, 1:]).sum(-2) / math.sqrt(d)
    return y.flatten(-2), saved


def _expanded(data, pos, scale):
    """Score the soft arm without evolving any recurrent matrix.

    At flattened update j store u_j = beta_j f_j(v_j - prediction).
    Its contribution at i is weighted by exp(clock_i-clock_j), with a
    single decay per token, before any of that token's updates.
    """
    q, k, v, log_g, beta = data
    n, _, d = q.shape
    f = v.shape[-1]
    keys = k.flatten(1, 2)
    values = v.flatten(1, 2)
    rates = beta.flatten(1, 2)
    clock = log_g.cumsum(1).repeat_interleave(3, dim=1)
    length = 3 * (int(pos[:, 3].max()) + 1)
    write = (3 * pos[:, 1:3] + 2).repeat_interleave(2, dim=1)
    direction = 1 - 2 * (torch.arange(f) % 2)
    offset = v.new_tensor([-1, 1, -1, 1])[:, None] * direction * 4 * scale
    history = v.new_empty((n, length, 4 * f))
    for i in range(length):
        if i:
            dot = torch.bmm(keys[:, :i], keys[:, i, :, None]).squeeze(2)
            weight = dot * (clock[:, i, None] - clock[:, :i]).exp()
            predicted = torch.bmm(weight[:, None, :], history[:, :i]).view(n, 4, f)
        else:
            predicted = v.new_zeros((n, 4, f))
        residual = values[:, i, None, :] + (write == i)[..., None] * offset - predicted
        divisor = (1 + residual.square().mean(-1, keepdim=True) / scale.square()).sqrt()
        innovation = torch.where((write <= i)[..., None], residual / divisor, residual)
        history[:, i] = (rates[:, i, None, None] * innovation).flatten(1)
    keys = keys[:, :length]
    ends = pos[:, 2:]
    row = torch.arange(n)[:, None]
    final = ends * 3 + 2
    # Mask future terms before exponentiation, avoiding overflow on padding.
    delta = clock[row, final][..., None] - clock[:, None, :length]
    future = torch.arange(length) > final[..., None]
    weights = delta.masked_fill(future, -torch.inf).exp()
    dots = torch.bmm(q[row, ends], keys.transpose(1, 2))
    read = torch.bmm(dots * weights, history).reshape(n, 2, 4, f) / math.sqrt(d)
    # Audited matrices do not enter the above predictions or final reads.
    audits = []
    for delay in weights.unbind(1):
        state = torch.bmm((delay[..., None] * keys).transpose(1, 2), history)
        audits.append(state.reshape(n, d, 4, f).transpose(1, 2))
    return read.transpose(1, 2).flatten(-2), torch.stack(audits, dim=2)


def _replay(data, pos, scale, reference):
    """Reverse all signs, withdraw both write and gate, then replay each path."""
    opposite = (0, 2, 1, 4, 3, 6, 5, 8, 7)
    for order in (opposite, (0,) * len(_MODES), tuple(range(len(_MODES)))):
        actual = _dense(data, pos, scale, tuple(_MODES[i] for i in order))
        for x, y in zip(actual, reference, strict=True):
            if not torch.equal(
                x.view(torch.int64), y[:, list(order)].view(torch.int64)
            ):
                return False
    return True


def _batch(data, pos, scale, *, replay):
    y, states = _dense(data, pos, scale)
    folded, audit = _expanded(data, pos, scale)
    fixed = y[:, 1:5]
    soft = y[:, 5:]
    final = states[:, 5:, 2]
    changed = (final - states[:, :1, 2]).abs().flatten(2).amax(-1) > 1e-10
    result = {
        "base": y[:, 0],
        "fixed": fixed.unflatten(1, (2, 2)),
        "soft": soft.unflatten(1, (2, 2)),
        "folded": folded.unflatten(1, (2, 2)),
        "changed": changed.sum(0).reshape(2, 2),
        "maxStateError": (states[:, 5:, 1:] - audit).abs().max(),
        "maxReadError": (soft - folded).abs().max(),
        "maxSuppressionChange": (soft - fixed).abs().max(),
    }
    if replay:
        result["replay"] = torch.tensor(_replay(data, pos, scale, (y, states)))
    return result


@torch.inference_mode()
def _collect(net, batch, pos):
    # Only first-head projections and text summaries are needed past prefill.
    # Hold the training portion in RAM until its valid-token RMS is known.
    training = {}
    energy = torch.zeros((), dtype=torch.float64)
    size = 0
    for i in range(0, _TRAIN, _BATCH):
        j = slice(i, i + _BATCH)
        training[i] = _prepare(net, batch[j], pos[j])
        valid = torch.arange(batch.shape[1])[None] <= pos[j, 3, None]
        values = training[i][1][2][valid]
        energy += values.square().sum()
        size += values.numel()
    scale = (energy / size).sqrt()
    if not torch.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid train-only V RMS")
    chunks = []
    for i in range(0, _N, _BATCH):
        j = slice(i, i + _BATCH)
        text, data = training.pop(i) if i < _TRAIN else _prepare(net, batch[j], pos[j])
        chunk = _batch(data, pos[j], scale, replay=i == 0)
        chunks.append({"text": text, **chunk})
        print("completed batch", i // _BATCH, flush=True)
    out = {
        k: torch.cat([c[k] for c in chunks])
        for k in ("text", "base", "fixed", "soft", "folded")
    }
    out.update({k: torch.stack([c[k] for c in chunks]).max() for k in _AUDITS})
    out.update(
        {
            "scale": scale,
            "replay": chunks[0]["replay"],
            "changed": torch.stack([c["changed"] for c in chunks]).sum(0),
        }
    )
    return out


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
        raise ValueError("Expected two-clause prompts and eight controls")
    path = dest.parent / "checkpoint"
    net = _load(path)
    config = net.c
    if (
        config["linear_num_householder"],
        config["linear_key_head_dim"],
        config["linear_value_head_dim"],
    ) != (3, 64, 32):
        raise ValueError("Unexpected GDP layout")
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    batch, pos, lengths = segments(tok, inp["segments"])
    result = _collect(net, batch, pos)
    result["lengths"] = lengths
    result["generalIdentity"] = _general(net, tok, inp["general"]).all()
    if (
        result["text"].shape != (_N, 2, 4, 3072)
        or result["base"].shape != (_N, 64)
        or any(result[k].shape != (_N, 2, 2, 64) for k in ("fixed", "soft", "folded"))
        or any(not torch.isfinite(t).all() for t in result.values())
    ):
        raise ValueError("Invalid JETTY capture")
    save(
        dest,
        "capture",
        src,
        ["prompts.json"],
        {name: t.numpy() for name, t in result.items()},
    )

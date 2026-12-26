"""SCHOONER. Fold the fixed convolution history for one replaceable query."""

import json
import math

import rtm_repair_memodaydory_steerage as s
import torch
import torch.nn.functional as F


def fold(net, mem: s.g.Memory) -> s.g.Memory:
    """The reduced cache is valid only for replacements at this same position."""
    weight = net.w[s.cache._MIX + "conv1d.weight"][:, 0]
    history = mem.previous.tail
    if history.shape != (len(mem.x), weight.shape[1] - 1, weight.shape[0]):
        raise ValueError("Expected an unfolded convolution history")
    tail = (history.transpose(1, 2) * weight[:, :-1]).sum(-1)
    return mem._replace(previous=s.cache.Cache(tail, mem.previous.state))


def first(mem: s.g.Memory, n: int) -> s.g.Memory:
    """Copy the first n contexts without retaining storage for the other rows."""
    if not 0 < n <= len(mem.x):
        raise ValueError("Invalid context count")

    def take(tensor):
        return tensor[:n].clone(memory_format=torch.contiguous_format)

    # The original slot is a shared token embedding, independent of the context.
    slot = mem.slot[:n] if mem.slot.stride(0) == 0 else take(mem.slot)
    return s.g.Memory(
        take(mem.x),
        take(mem.mean),
        slot,
        s.cache.Cache(take(mem.previous.tail), take(mem.previous.state)),
        take(mem.direction),
        take(mem.offset),
        take(mem.gate),
    )


def next_query(net, mem, slot):
    """Apply the final tap, then transport the new query backwards through the gates."""
    proj, packed, decay, beta = s.cache._project(net, slot)
    last = net.w[s.cache._MIX + "conv1d.weight"][:, 0, -1]
    convolved = mem.previous.tail + packed * last
    c = net.c
    m = c["linear_num_householder"]
    h, d = c["linear_num_key_heads"], c["linear_key_head_dim"]
    n, f = c["linear_num_value_heads"], c["linear_value_head_dim"]
    v, k, q = F.silu(convolved).split((m * n * f, m * h * d, h * d), dim=-1)
    value = v.unflatten(-1, (m, n, f))
    key = s.g.unit(k.unflatten(-1, (m, h, d))).repeat_interleave(n // h, dim=-2)
    query = s.g.unit(q.unflatten(-1, (h, d))).repeat_interleave(n // h, dim=-2)
    query = query / math.sqrt(d)
    gates = beta.reshape(len(slot), m, n, 1)
    offset = v.new_zeros(len(slot), n, f)
    for j in reversed(range(m)):
        factor = (query * key[:, j]).sum(-1, keepdim=True) * gates[:, j]
        offset = offset + factor * value[:, j]
        query = query - key[:, j] * factor
    gate = F.silu(net.linear(s.cache._MIX + "z_proj", proj))
    return mem._replace(
        slot=slot, direction=query * decay.exp()[..., None], offset=offset, gate=gate
    )


def predict(net, folded: s.g.Memory, cal, theta, key="matrix") -> s.Prediction:
    if key not in ("matrix", "exact") or folded.previous.tail.ndim != 2:
        raise ValueError("Expected folded memory and matrix or exact reads")
    parts = s.factors(torch.cat((folded.x, cal), 1), theta, key)
    state = folded.previous.state
    if key == "matrix":
        state = state + s.materialize(parts)
    initial = s.read(net, folded, state, parts, key)
    route = s.redirect(initial, cal, theta, key)
    moved = next_query(net, folded, s.position(net, route))
    second = s.read(net, moved, state, parts, key)
    return s.finish(folded.mean, initial, second, route, theta)


def elements(mem):
    """Logical elements per row, including the expanded eight-entry slot."""
    return sum(
        tensor[0].numel()
        for tensor in (
            mem.x,
            mem.mean,
            mem.slot,
            *mem.previous,
            mem.direction,
            mem.offset,
            mem.gate,
        )
    )


@torch.no_grad()
def audit():
    net = s.g.network(37)
    x = (
        torch.tensor(
            [
                [1, 0, 1, 0, -1, 0, 0, 1],
                [0, -2, 0, -1, 2, 1, 1, 0],
                [-2, 1, 0, 0, 1, 0, -1, 2],
            ],
            dtype=s.g.DT,
        )
        / 4
    )
    bits = torch.tensor([[0] * 8, [0, 1] * 4, [1] * 8])
    theta = 0.2 * torch.arange(1, s.PARAMETERS + 1, dtype=s.g.DT).sin()
    original = s.g.memory(net, x)
    folded = fold(net, original)
    sizes = {"original": elements(original), "folded": elements(folded)}
    s.require(sizes == {"original": 220, "folded": 124}, "Retained elements")
    errors = {}
    for stage in ("initial", "corrected"):
        if stage == "corrected":
            bits[0, 0] ^= 1
        cal = s.l.features(bits, False)
        literal = s.predict(net, original, cal, theta, "literal")
        errors[stage] = {}
        for key in ("matrix", "exact"):
            result = predict(net, folded, cal, theta, key)
            delta = {
                name: (a - b).abs().max().item()
                for name, a, b in zip(
                    s.Prediction._fields, result, literal, strict=True
                )
            }
            s.require(all(d < 1e-12 for d in delta.values()), "Literal read mismatch")
            errors[stage][key] = delta
    return {
        "experiment": "SCHOONER",
        "elementsPerRowIncludingSlot": sizes,
        "tailPerRow": [
            original.previous.tail[0].numel(),
            folded.previous.tail[0].numel(),
        ],
        "maxAbsVsLiteral": errors,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(audit(), sort_keys=True, allow_nan=False))

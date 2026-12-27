"""SWAMPHEN. An exact fork at the first affected linear-attention row.

For the no-write and write alternatives, layer 0 is wholly shared. Layer 1
is pointwise, so only the selected command's last row needs a second pass.
Layer 2 must resume with both the matrix *and* the raw convolution history.
The prefix sharing is equally available to a direct calculation.

Counts describe one pair, excluding audit-only reruns, output comparisons,
weights and temporary tensors. They are neither timings nor peak RSS.
"""

import json
import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_model import Dory, recurrent, unit
from rtm_repair_memodaydory_wake import fixture

TOL = 1e-9
SEEDS = range(3401001, 3401009)
POSITIONS = (1, 7, 14)  # zero-based, adjacent two-token command ends here
LENGTH = 16
ROWS = 8


class Memory(NamedTuple):
    matrix: torch.Tensor
    history: torch.Tensor


class Fork(NamedTuple):
    command: torch.Tensor
    after: torch.Tensor
    state: Memory


def gate(first):
    return 1 + 0.5 * torch.tanh(
        first / (first.square().mean(-1, keepdim=True) + 1e-5).sqrt()
    )


def advance(net, x, state=None):
    """Run a contiguous layer-two chunk, preserving only actual history rows."""
    key = "model.layers.2."
    path = key + "mixer."
    u = net.norm(x) * net.w[key + "norm.weight"]
    b, t, _ = u.shape
    c = net.c
    m, n, f = (
        c["linear_num_householder"],
        c["linear_num_value_heads"],
        c["linear_value_head_dim"],
    )
    h, d = c["linear_num_key_heads"], c["linear_key_head_dim"]
    kernel = net.w[path + "conv1d.weight"][:, 0]
    width = kernel.size(1)

    def project(tag):
        return net.linear(path + tag + "_proj", u)

    packed = torch.cat([project(tag) for tag in "vkq"], -1)
    if state is None:
        state = Memory(u.new_zeros(b, n, d, f), packed[:, :0])
    matrix, history = state
    if matrix.shape != (b, n, d, f) or history.size(1) >= width or not t:
        raise ValueError("invalid continuation")
    raw = torch.cat((history, packed), dim=1)
    padded = F.pad(raw, (0, 0, width - 1 - history.size(1), 0))
    convolved = (padded.unfold(1, width, 1) * kernel).sum(-1)
    # Clone the short tail so the retained storage cannot pin the entire prefix.
    tail = raw[:, max(0, raw.size(1) - width + 1) :].clone(
        memory_format=torch.contiguous_format
    )
    v, k, q = F.silu(convolved).split((m * n * f, m * h * d, h * d), dim=-1)
    q = unit(q.reshape(b, t, h, d)).repeat_interleave(n // h, dim=2)
    k = unit(k.reshape(b, t, m, h, d)).repeat_interleave(n // h, dim=3)
    v = v.reshape(b, t, m, n, f)
    decay = -net.w[path + "A_log"].exp() * F.softplus(
        project("a") + net.w[path + "dt_bias"]
    )
    beta = project("b").sigmoid().reshape(b, t, m, n)
    outputs = []
    for i in range(t):
        # Out-of-place updates preserve the fork for withdrawal and reapplication.
        matrix = matrix * decay[:, i].exp()[..., None, None]
        for j in range(m):
            column = k[:, i, j, ..., None]
            prediction = (matrix * column).sum(-2)
            step = beta[:, i, j, :, None] * (v[:, i, j] - prediction)
            matrix = matrix + column * step.unsqueeze(-2)
        outputs.append((matrix * q[:, i, ..., None]).sum(-2) / math.sqrt(d))
    reading = torch.stack(outputs, 1).reshape(b, t, n * f) * F.silu(project("z"))
    normalized = net.norm(reading.reshape(b, t, h, -1)).reshape(b, t, n * f)
    result = x + net.linear(path + "out_proj", normalized * net.w[path + "norm.weight"])
    return result, Memory(matrix, tail)


def full(net, x, p, enabled):
    h = net.layer(x, 0)
    if enabled:
        h[:, p] = h[:, p] * gate(h[:, p - 1])
    y = net.layer(h, 1)
    return h, y, net.layer(y, 2)


def prepare(net, x, p):
    """Diagnostic prefix outputs are not needed to resume a branch."""
    if not 1 <= p < x.size(1) - 1:
        raise ValueError("need a two-token command and an unaffected final token")
    h = net.layer(x, 0)
    y = net.layer(h[:, :p], 1)
    prefix, state = advance(net, y)
    after = net.layer(h[:, p + 1 :], 1)
    return Fork(h[:, p - 1 : p + 1].clone(), after, state), (h[:, :p], y, prefix)


def resume(net, fork, enabled):
    first, last = fork.command.unbind(1)
    value = last * gate(first) if enabled else last
    h1 = torch.cat((net.layer(value[:, None], 1), fork.after), 1)
    h2, state = advance(net, h1, fork.state)
    return value, h1, h2, *state


def same(a, b):
    return all(
        torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))
        for x, y in zip(a, b, strict=True)
    )


def maxabs(x):
    if not torch.isfinite(x).all():
        raise ArithmeticError("non-finite result")
    return x.abs().max().item()


def ledger(fork, p):
    """Per sequence. Only the fork payload survives from one branch to the next."""
    b = fork.command.size(0)
    t = p + 1 + fork.after.size(1)
    full_rows = [2 * t] * 3
    shared_rows = [t, t + 1, 2 * t - p]
    sizes = [x.numel() // b for x in (*fork.state, fork.command, fork.after)]
    return {
        "twoFullRows": full_rows,
        "sharedRows": shared_rows,
        "savedRows": [x - y for x, y in zip(full_rows, shared_rows, strict=True)],
        "savedTotal": sum(full_rows) - sum(shared_rows),
        "savedIfLayer0AlreadyShared": 2 * t - (t + 1) + p,
        "matrix": sizes[0],
        "convHistory": sizes[1],
        "attentionState": sum(sizes[:2]),
        "commandPair": sizes[2],
        "commonMlpTail": sizes[3],
        "forkElements": sum(sizes),
        "forkBytesFP64": 8 * sum(sizes),
    }


def compare(net, x, p):
    references = [full(net, x, p, z) for z in (False, True)]
    fork, prefix = prepare(net, x, p)
    snapshot = tuple(z.clone() for z in (*fork.state, fork.command, fork.after))
    off, on, undo, again = [resume(net, fork, z) for z in (False, True, False, True)]
    errors = []
    for (h, y, z), branch in zip(references, (off, on), strict=True):
        errors.extend(
            maxabs(a - b[:, :p]) for a, b in zip(prefix, (h, y, z), strict=True)
        )
        errors.extend(
            [
                maxabs(branch[0] - h[:, p]),
                maxabs(branch[1] - y[:, p:]),
                maxabs(branch[2] - z[:, p:]),
            ]
        )
    base, written = references

    def changed(a, b):
        return int(((a - b).abs().amax(-1) > TOL).sum())

    delta = base[2][:, -1] - written[2][:, -1]
    return {
        "position": p,
        "rows": len(x),
        "writeChanged": changed(base[0][:, p], written[0][:, p]),
        "changedLayer1Rows": changed(base[1], written[1]),
        "lastBeforeAttention": changed(base[1][:, -1], written[1][:, -1]),
        "lastBeforeAttentionBitExact": same((base[1][:, -1],), (written[1][:, -1],)),
        "lastChanged": changed(base[2][:, -1], written[2][:, -1]),
        "lastMinDelta": delta.abs().amax(-1).min().item(),
        "lastMaxDelta": maxabs(delta),
        "maxError": max(errors),
        "matches": max(errors) <= TOL,
        "withdrawn": same(off, undo),
        "reapplied": same(on, again),
        "forkUnchanged": same(snapshot, (*fork.state, fork.command, fork.after)),
        "ledger": ledger(fork, p),
    }


def summary(rows):
    counts = (
        "rows",
        "writeChanged",
        "changedLayer1Rows",
        "lastBeforeAttention",
        "lastChanged",
    )
    proofs = (
        "matches",
        "withdrawn",
        "reapplied",
        "forkUnchanged",
        "lastBeforeAttentionBitExact",
    )
    return {
        **{k: sum(item[k] for item in rows) for k in counts},
        **{k: all(item[k] for item in rows) for k in proofs},
        "lastMinDelta": min(item["lastMinDelta"] for item in rows),
        "lastMaxDelta": max(item["lastMaxDelta"] for item in rows),
        "maxError": max(item["maxError"] for item in rows),
    }


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    costs = {}
    for seed in SEEDS:
        cfg, w, ids = fixture(seed, rows=ROWS, length=LENGTH)
        net = Dory(cfg, w, backend=recurrent)
        x = w["model.embed_tokens.weight"][ids]
        for p in POSITIONS:
            result = compare(net, x, p)
            cost = result.pop("ledger")
            if costs.setdefault(str(p), cost) != cost:
                raise ArithmeticError("inconsistent ledger")
            rows.append({"seed": seed, **result})
    out = {
        "summary": summary(rows),
        "byPosition": {
            str(p): summary([r for r in rows if r["position"] == p]) for p in POSITIONS
        },
        "ledger": costs,
        "rows": rows,
        "tolerance": TOL,
        "note": "Positions are zero-based command ends. The same inputs are reused across three placements. No semantic labels. Delta is the maximum absolute coordinate difference per final token. Per-sequence row counts for layers 0,1,2 exclude replays. The same shared path is available to direct computation. Fork bytes exclude transient buffers, original inputs, validation data and weights. No latency or peak RSS measurement.",
    }
    print(json.dumps(out, sort_keys=True, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()

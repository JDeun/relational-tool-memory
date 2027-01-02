"""YELLOWLEGS. A one-row conditioned read without a second state matrix.

A layer-zero change occurs only on the last row of the selected command.
Earlier rows are causal and layer one is pointwise. For that last row,
layer two applies m updates S <- (I-beta*k*k.T) S + beta*k*v.T after a
single token decay. Pull the final query through these maps in reverse,
accumulating the additive value terms. The result is a read, not a state
which could generate the counterfactual suffix.
"""

import json
import math

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_model import Dory, recurrent, unit
from rtm_repair_memodaydory_swamphen import advance, maxabs, same
from rtm_repair_memodaydory_wake import fixture

TOL = 1e-9
SEEDS = range(3701201, 3701209)
POSITIONS = (2, 7, 13)
ROWS = 8
LENGTH = 16


def write(first, last):
    delta = first - last
    rms = (delta.square().mean(-1, keepdim=True) + 1e-5).sqrt()
    return last * (1 + 0.5 * torch.tanh(delta / rms))


def pullback(matrix, query, keys, values, beta, decay, reverse=True):
    """Normalized keys and queries, with actual (exponentiated) token decay."""
    b, n, d, f = matrix.shape
    m = keys.size(1)
    direction = query / math.sqrt(d)
    offset = matrix.new_zeros(b, n, f)
    for j in reversed(range(m)) if reverse else range(m):
        k = keys[:, j]
        alpha = (direction * k).sum(-1, keepdim=True) * beta[:, j, :, None]
        offset.addcmul_(alpha, values[:, j])
        direction.addcmul_(alpha, k, value=-1)
    direction.mul_(decay[..., None])
    # view cannot silently materialize a matrix-sized copy.
    read = torch.bmm(direction.view(b * n, 1, d), matrix.view(b * n, d, f))
    return offset.add_(read.view(b, n, f))


def conditioned(net, x, state, *, reverse=True, history=True):
    """x is the changed token's layer-one state, shape [batch,hidden]."""
    layer = "model.layers.2."
    path = layer + "mixer."
    weight = net.w
    u = net.norm(x) * weight[layer + "norm.weight"]

    def proj(tag):
        return net.linear(path + tag + "_proj", u)

    b, n, d, f = state.matrix.shape
    h = net.c["linear_num_key_heads"]
    m = net.c["linear_num_householder"]
    kernel = weight[path + "conv1d.weight"][:, 0]
    current = torch.cat([proj(tag) for tag in "vkq"], -1)
    tail = state.history if history else state.history[:, :0]
    raw = torch.cat((tail, current[:, None]), dim=1)
    window = F.pad(raw, (0, 0, kernel.size(1) - raw.size(1), 0))
    v, k, q = F.silu((window.transpose(1, 2) * kernel).sum(-1)).split(
        (m * n * f, m * h * d, h * d), -1
    )
    query = unit(q.reshape(b, h, d)).repeat_interleave(n // h, dim=1)
    keys = unit(k.reshape(b, m, h, d)).repeat_interleave(n // h, dim=2)
    values = v.reshape(b, m, n, f)
    beta = proj("b").sigmoid().reshape(b, m, n)
    decay = (
        -weight[path + "A_log"].exp() * F.softplus(proj("a") + weight[path + "dt_bias"])
    ).exp()
    read = pullback(state.matrix, query, keys, values, beta, decay, reverse)
    gated = read.reshape(b, n * f) * F.silu(proj("z"))
    normalized = net.norm(gated.reshape(b, h, -1)).reshape(b, n * f)
    return x + net.linear(path + "out_proj", normalized * weight[path + "norm.weight"])


def ledger(state, length):
    b, n, d, f = state.matrix.shape
    history = state.history.numel() // b
    matrix = n * d * f
    return {
        "commonMatrix": matrix,
        "commonHistory": history,
        "commonState": matrix + history,
        "forwardBranchMatrix": matrix,
        "adjointBranchMatrix": 0,
        "query": n * d,
        "valueAccumulator": n * f,
        "adjointVectors": n * (d + f),
        "twoFullRows": [length, 2 * length, 2 * length],
        "sharedOneRow": [length, length + 1, length + 1],
    }


def changed(left, right):
    return int(((left - right).abs().flatten(1).amax(1) > TOL).sum())


def compare(net, x, p):
    h0 = net.layer(x, 0)
    replacement = write(h0[:, p - 2], h0[:, p])
    h1 = net.layer(h0, 1)
    original = net.layer(h1, 2)
    intervention = h0.clone()
    intervention[:, p] = replacement
    full1 = net.layer(intervention, 1)
    full2 = net.layer(full1, 2)
    cmd = slice(p - 2, p + 1)
    reference = full2[:, cmd].mean(1)
    prefix, state = advance(net, h1[:, :p])
    snapshot = tuple(t.clone() for t in state)  # validation only
    one = net.layer(replacement[:, None], 1)
    forward, _ = advance(net, one, state)
    new = conditioned(net, one[:, 0], state)
    wrong = conditioned(net, one[:, 0], state, reverse=False)
    cleared = conditioned(net, one[:, 0], state, history=False)
    skipped = conditioned(net, h1[:, p], state)
    again = conditioned(net, one[:, 0], state)
    tail, plain_state = advance(net, h1[:, p:], state)
    plain = torch.cat((prefix, tail), 1)
    _, whole_state = advance(net, h1)
    mean = plain[:, cmd].mean(1) + (new - plain[:, p]) / 3
    hybrid = plain.clone()
    hybrid[:, p] = new
    target = original.clone()
    target[:, p] = full2[:, p]
    errors = {
        "oneMlp": maxabs(one[:, 0] - full1[:, p]),
        "oneAttention": maxabs(new - full2[:, p]),
        "forwardRead": maxabs(new - forward[:, 0]),
        "mean": maxabs(mean - reference),
        "meanByReplacement": maxabs(hybrid[:, cmd].mean(1) - reference),
        "unchangedPrefix": maxabs(prefix - full2[:, :p]),
        "plain": maxabs(plain - original),
        "hybrid": maxabs(hybrid - target),
        "restored": maxabs(skipped - original[:, p]),
        "finalMatrix": maxabs(whole_state.matrix - plain_state.matrix),
        "finalHistory": maxabs(whole_state.history - plain_state.history),
    }
    if (
        max(errors.values()) > TOL
        or not same(snapshot, state)
        or not same((new,), (again,))
    ):
        raise ArithmeticError("Conditional read or preserved state failed")
    contrasts = {"wrongOrder": wrong, "erasedHistory": cleared, "noWrite": skipped}
    return {
        "position": p,
        "rows": len(x),
        "errors": errors,
        "forkPreserved": same(snapshot, state),
        "reapplied": same((new,), (again,)),
        "differences": {
            **{k: changed(v, full2[:, p]) for k, v in contrasts.items()},
            "suffix": changed(hybrid[:, p + 1 :], full2[:, p + 1 :]),
            "finalToken": changed(hybrid[:, -1], full2[:, -1]),
        },
        "maxSuffixDifference": maxabs(hybrid[:, p + 1 :] - full2[:, p + 1 :]),
    }, ledger(state, x.size(1))


def summarize(rows):
    errors = {k: max(row["errors"][k] for row in rows) for k in rows[0]["errors"]}
    return {
        "rows": sum(r["rows"] for r in rows),
        "maxError": max(errors.values()),
        "errors": errors,
        "forkPreserved": all(r["forkPreserved"] for r in rows),
        "reapplied": all(r["reapplied"] for r in rows),
        "differences": {
            k: sum(r["differences"][k] for r in rows) for k in rows[0]["differences"]
        },
        "maxSuffixDifference": max(r["maxSuffixDifference"] for r in rows),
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
            row, cost = compare(net, x, p)
            if costs.setdefault(str(p), cost) != cost:
                raise ArithmeticError("Row counts changed")
            rows.append({"seed": seed, **row})
    result = {
        "summary": summarize(rows),
        "rows": rows,
        "ledger": costs,
        "tolerance": TOL,
        "byPosition": {
            str(p): summarize([r for r in rows if r["position"] == p])
            for p in POSITIONS
        },
        "note": "FP64. Positions reuse the same independent input rows. Differences count sequences above tolerance. Ledger per sequence, layers 0,1,2 with shared layer 0. Common state is live before the plain path advances. Both one-row alternatives can share the prefix. Counts omit audit clones and replays, projections, convolution windows, weights, field accumulators, normalization and temporary buffers. No speed or RSS inference. A direct reader can also use the adjoint.",
    }
    print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()

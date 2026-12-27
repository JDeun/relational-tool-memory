"""GREYLAG. Exact linear read of an intervened toy Dory MLP at layer one.

For sign s, normalized up-projection is (P x + s P d)/sqrt(
(x.x + d.d + 2s x.d)/H + eps), P = W_up diag(gamma). The unnormalized
residual reads as r.x + s r.d. For squared ReLU outputs a, the down term
reads as (r W_down).a. Neither the written token nor its layer-one hidden
state is required by this split form. It does not yield a layer-two input.

The implementation batches reference checks. The workspace ledger describes
an explicit streaming schedule for one example, not the batched verifier.
"""

import json
import math

import torch
from rtm_repair_memodaydory_model import Dory, recurrent
from rtm_repair_memodaydory_wake import fixture

LENGTHS = (1, 4, 16)
TOL = 1e-9
SEEDS = range(3301001, 3301009)
ROWS = 64
F = torch.float64
PREFIX = 6


def coefficients(net, read):
    layer = "model.layers.1."
    up = net.w[layer + "mixer.up_proj.weight"]
    gamma = net.w[layer + "norm.weight"]
    down = net.w[layer + "mixer.down_proj.weight"]
    return up * gamma, read @ down, net.c["rms_norm_eps"]


def native(net, h0, d, read, sign):
    """Run the complete sequence through the original MLP."""
    state = h0.clone()
    state[:, PREFIX:] += sign * d[:, None]
    if not torch.equal(state[:, :PREFIX], h0[:, :PREFIX]):
        raise ArithmeticError("changed prefix")
    hidden = net.layer(state, 1)
    return state, hidden, hidden[:, PREFIX:].mean(1) @ read


def expanded(x, d, read, params, signs, *, freeze_norm=False):
    """Share three inner products and both projections across signs."""
    up, down, eps = params
    xx = x.square().sum(-1)
    dd = d.square().sum(-1, keepdim=True)
    xd = (x * d[:, None]).sum(-1)
    projected, direction = x @ up.T, d @ up.T
    residual, offset = x @ read, d @ read
    results = []
    for sign in signs:
        norm2 = xx if freeze_norm else xx + dd + 2 * sign * xd
        inverse = (norm2 / x.size(-1) + eps).rsqrt()
        pre = projected + sign * direction[:, None]
        nonlinear = (pre * inverse[..., None]).relu().square() @ down
        results.append((residual + sign * offset[:, None] + nonlinear).mean(1))
    return torch.stack(results)


def folded(x, d, read, params, signs):
    """Direct token intervention with the same contraction of the down map."""
    up, down, eps = params
    out = []
    for sign in signs:
        score = x.new_zeros(len(x))
        for token in x.unbind(1):
            y = token + sign * d
            scale = (y.square().mean(-1, keepdim=True) + eps).rsqrt()
            score += y @ read + ((y @ up.T) * scale).relu().square() @ down
        out.append(score / x.size(1))
    return torch.stack(out)


def ledger(t, k):
    """Rows and coordinates per request, excluding unchanged layer zero.

    Scratch counts FP64 vector slots only, omitting scalar registers, loop
    variables and library workspaces. The direct streaming schedules process
    signs serially per token, reducing to k scalar sums. NativeFull models
    a reusable residual buffer and a separate, materialized MLP output, with
    channelwise normalization folded into the up map for the ledger. A tiled
    native implementation need not hold that full output. It can also fold
    the final read, in which case it has the TokenFolded schedule.
    """
    if k not in (1, 2) or t < 1:
        raise ValueError("one or two directions and at least one ending token")
    h, m = 8, 13

    def item(rows, full, scratch):
        return {
            "upInputRows": rows,
            "downHiddenCoordinates": k * full * h,
            "contractedScalarReads": 0 if full else k * t,
            "retainedBranchVectors": 0,
            "sumScalars": k,
            "scratchBreakdown": scratch,
            "vectorScratchFP64": sum(scratch.values()),
            "vectorScratchBytes": 8 * sum(scratch.values()),
        }

    return {
        "endingTokens": t,
        "signs": k,
        "shared": {
            "prefixTokens": PREFIX,
            "layerZeroRows": PREFIX + t,
            "contrastScalars": h,
            "precomputedGammaFoldedUpScalars": m * h,
            "precomputedDownReadScalarsForFoldedPaths": m,
        },
        "nativeFull": item(
            k * (PREFIX + t),
            PREFIX + t,
            {
                "written": (PREFIX + t) * h,
                "activation": (PREFIX + t) * m,
                "down": (PREFIX + t) * h,
            },
        ),
        "nativeToken": item(k * t, t, {"written": h, "activation": m, "down": h}),
        "tokenFolded": item(k * t, 0, {"written": h, "activation": m}),
        "split": item(
            t + 1,
            0,
            {"direction": m, "projection": m, "activationIfTwoSigns": (k - 1) * m},
        ),
    }


def identical(x, y):
    return torch.equal(
        x.contiguous().view(torch.int64), y.contiguous().view(torch.int64)
    )


def maximum(x):
    if not torch.isfinite(x).all():
        raise ArithmeticError("non-finite score")
    return x.abs().max().item()


def mismatch(x, y):
    return int(((x > 0) != (y > 0)).sum())


def check(net, h0, read):
    if h0.shape[1] <= PREFIX or h0.dtype != F:
        raise ValueError("expected FP64 command and ending rows")
    x = h0[:, PREFIX:]
    d = (h0[:, :3].mean(1) - h0[:, 3:PREFIX].mean(1)) / 2
    params = coefficients(net, read)
    signs = (1, -1)
    ref = [native(net, h0, d, read, s) for s in signs]
    targets = torch.stack([z[-1] for z in ref])
    base = native(net, h0, d, read, 0)[-1]
    both = expanded(x, d, read, params, signs)
    singles = torch.cat([expanded(x, d, read, params, (s,)) for s in signs])
    token = folded(x, d, read, params, signs)
    approx = expanded(x, d, read, params, signs, freeze_norm=True)

    restored = True
    for s, previous, old in zip(signs, ref, both, strict=True):
        rerun = native(net, h0, d, read, s)
        again = expanded(x, d, read, params, (s,))[0]
        restored &= all(identical(a, b) for a, b in zip(previous, rerun, strict=True))
        restored &= identical(old, again)
    errors = [maximum(y - targets) for y in (both, singles, token)]
    disagreements = [mismatch(y, targets) for y in (both, singles, token)]
    discrepancy = targets.sum(0) - 2 * base
    return {
        "rows": len(x),
        "signedRows": targets.numel(),
        "splitMaxError": errors[0],
        "singleMaxError": errors[1],
        "tokenMaxError": errors[2],
        "splitDisagreements": disagreements[0],
        "singleDisagreements": disagreements[1],
        "tokenDisagreements": disagreements[2],
        "frozenMaxError": maximum(approx - targets),
        "frozenDisagreements": mismatch(approx, targets),
        "nonadditiveRows": int((discrepancy.abs() > TOL).sum()),
        "nonadditiveMax": maximum(discrepancy),
        "oppositeAnswers": mismatch(targets[0], targets[1]),
        "restoredAndReapplied": restored,
        "directTie": max(errors) <= TOL and sum(disagreements) == 0,
    }


def trial(seed):
    cfg, w, _ = fixture(seed, rows=1, length=1)
    net = Dory(cfg, w, backend=recurrent)
    read = torch.tensor([1, -1] * 4, dtype=F) / math.sqrt(8)
    out = {}
    for i, t in enumerate(LENGTHS, 1):
        generator = torch.Generator().manual_seed(seed + 100 * i)
        ids = torch.randint(1, 32, (ROWS, PREFIX + t), generator=generator)
        h0 = net.layer(w["model.embed_tokens.weight"][ids], 0)
        out[str(t)] = check(net, h0, read)
    return out


def combine(rows):
    out = {}
    for k in rows[0]:
        values = [r[k] for r in rows]
        if type(values[0]) is bool:
            out[k] = all(values)
        elif "Max" in k:
            out[k] = max(values)
        else:
            out[k] = sum(values)
    return out


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    trials = {str(seed): trial(seed) for seed in SEEDS}
    lengths = {str(t): combine([v[str(t)] for v in trials.values()]) for t in LENGTHS}
    result = {
        "summary": combine(list(lengths.values())),
        "byLength": lengths,
        "bySeed": trials,
        "ledger": [ledger(t, k) for t in LENGTHS for k in (1, 2)],
        "tolerance": TOL,
        "note": "Per-example ledger counts known vectors in a streaming schedule. Signs reuse buffers. The split form also needs three scalar inner products (one d.d per row and x.x, x.d per token). Cached weights and common ending inputs are excluded. No timing, RSS, layer two or semantic accuracy is measured.",
    }
    print(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()

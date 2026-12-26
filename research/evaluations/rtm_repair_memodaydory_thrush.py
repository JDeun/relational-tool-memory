"""THRUSH. Reverse only the transitions determined by a known suffix."""

import json
from collections import Counter, deque

import rtm_repair_memodaydory_grouse as g
import torch

k = g.k
SEEDS = range(1856101, 1856107)
LAGS = (6, 12, 18, 24)
BASE = 3
COPIES = 8
PRECISIONS = {"FP64": torch.float64, "FP32": torch.float32, "BF16": torch.bfloat16}


def tokens(prefixes, seed):
    rng = torch.Generator().manual_seed(seed)
    count = len(prefixes) * COPIES
    alphabet = torch.tensor([*range(12), 15])
    suffix = alphabet[torch.randint(len(alphabet), (count, max(LAGS)), generator=rng)]
    prefix = torch.tensor(prefixes).repeat_interleave(2 * COPIES)
    signal = torch.tensor([13, 14]).repeat(count)
    return prefix, signal, suffix.repeat_interleave(2, dim=0)


def stream(stack, prefix, signal, suffix):
    cache = k.t.expand(stack.prev[0], len(prefix))
    net = stack.nets[0]
    embed = net.w["model.embed_tokens.weight"]
    counter = Counter()
    for pos, ids in enumerate((prefix, signal, *suffix.T)):
        cache, _, _ = k.g.project(net, cache, embed[ids], counter)
        lag = pos - 1
        if lag == BASE or lag in LAGS:
            yield lag, cache.state


def undo(state, decay, beta, key, value):
    """S' = S + beta k (v - k' S). The final residual is scaled by
    1-beta k'k. Recover each previous matrix before undoing the decay.
    """
    gates = beta.reshape(value.shape[:-1])
    denom = 1 - gates * key.square().sum(-1)
    for j in reversed(range(key.size(1))):
        col = key[:, j, ..., None]
        residual = value[:, j] - (state * col).sum(-2)
        gain = gates[:, j] / denom[:, j]
        state = state - col * (gain[..., None] * residual).unsqueeze(-2)
    factor = decay.exp()
    return state / factor[..., None, None], denom, factor


def reverse(net, observed, suffix):
    """The first inverse uses suffix[-4:]. Roll a four-token projection
    window backward until the transition consuming suffix[3] is undone.
    Neither the signal, prefix nor reference cache is available here.
    """
    length = suffix.size(1)
    if length <= BASE or observed.dtype != torch.float64:
        raise ValueError("FP64 read and at least four suffix tokens required")
    table = net.w["model.embed_tokens.weight"]

    def project(i):
        _, packed, d, b = k.g.cache._project(net, table[suffix[:, i]])
        return packed, d, b

    window = deque(project(i) for i in range(length - 4, length))
    state = observed
    minimum = float("inf")
    min_decay = float("inf")
    bad = 0
    nonfinite = ~torch.isfinite(state).flatten(1).all(1)
    for i in range(length - 1, BASE - 1, -1):
        _, decay, beta = window[-1]
        packed = torch.stack([p for p, _, _ in window], dim=1).transpose(1, 2)
        value, key, _ = k.g.cache._parts(net, packed)
        state, denom, factor = undo(state, decay, beta, key, value)
        minimum = min(minimum, float(denom.min()))
        min_decay = min(min_decay, float(factor.min()))
        bad += int((denom <= 0).sum()) + int((factor <= 0).sum())
        nonfinite |= ~torch.isfinite(state).flatten(1).all(1)
        if i > BASE:
            window.pop()
            window.appendleft(project(i - 4))
    return state, {
        "min_denom": minimum,
        "min_decay": min_decay,
        "nonpositive_factors": bad,
        "nonfinite_any_step": int(nonfinite.sum()),
    }


def paired(x):
    return x.reshape(len(x) // 2, 2, -1)


def measure(reference, observed, estimate, head):
    x = paired(estimate)
    ref = paired(reference)
    inputs = paired(observed)
    weight, bias = head
    score = x @ weight + bias
    base = ref @ weight + bias
    finite = torch.isfinite(x).all(-1) & torch.isfinite(score)
    hits = finite & ((score >= 0) == torch.tensor([False, True]))
    agree = finite & ((score >= 0) == (base >= 0))
    abs_error = (x - ref).abs().amax(-1)
    ok = torch.isfinite(abs_error)
    return {
        "rows": score.numel(),
        "pairs": len(x),
        "hits": int(hits.sum()),
        "both": int(hits.all(-1).sum()),
        "negative_hits": int(hits[:, 0].sum()),
        "positive_hits": int(hits[:, 1].sum()),
        "agree": int(agree.sum()),
        "both_agree": int(agree.all(-1).sum()),
        "identical": int((inputs[:, 0] == inputs[:, 1]).all(-1).sum()),
        "nonfinite_rows": int((~finite).sum()),
        "nonfinite_elements": int((~torch.isfinite(x)).sum()),
        "ties": int((score == 0).sum()),
        "max_abs": float(abs_error[ok].max()) if bool(ok.any()) else None,
        "finite_error_rows": int(ok.sum()),
        "above_1e_10": int((abs_error[ok] > 1e-10).sum()),
        "above_1e_4": int((abs_error[ok] > 1e-4).sum()),
    }


@torch.no_grad()
def audit(seed):
    stack = k.t.make(seed)
    lag, train = next(stream(stack, *tokens(g.TRAIN, seed + 500)))
    if lag != BASE:
        raise ArithmeticError("wrong training reference")
    head = g.fit(paired(train))
    prefix, signal, suffix = tokens(g.TEST, seed + 600)
    steps = stream(stack, prefix, signal, suffix)
    lag, reference = next(steps)
    if lag != BASE:
        raise ArithmeticError("wrong test reference")
    result = {}
    for lag, state in steps:
        rows = {}
        for name, dtype in PRECISIONS.items():
            observed = state.to(dtype).double()
            recovered, info = reverse(stack.nets[0], observed, suffix[:, :lag].clone())
            rows[name] = {**measure(reference, observed, recovered, head), **info}
        result[str(lag)] = rows
    return {
        "seed": seed,
        "train": g.measure(paired(train), head),
        "reference": g.measure(paired(reference), head),
        "lags": result,
    }


def combine(rows):
    out = {}
    for key in rows[0]:
        values = [x[key] for x in rows if x[key] is not None]
        if key == "max_abs":
            out[key] = max(values, default=None)
        elif key.startswith("min_"):
            out[key] = min(values)
        else:
            out[key] = sum(values)
    out["identical_rate"] = out["identical"] / out["pairs"]
    return out


def main():
    cases = [audit(s) for s in SEEDS]
    summary = {
        str(lag): {
            p: combine([c["lags"][str(lag)][p] for c in cases]) for p in PRECISIONS
        }
        for lag in LAGS
    }
    return {
        "cases": cases,
        "summary": summary,
        "reference": g.combine([c["reference"] for c in cases]),
        "train": g.combine([c["train"] for c in cases]),
        "work_per_read": {
            str(n): {
                "fp64_projections": n,
                "convolution_windows": n - BASE,
                "inverse_rank_one_per_head": 3 * (n - BASE),
                "inverse_decay_per_head": n - BASE,
            }
            for n in LAGS
        },
        "scope": "Only the observed final matrix is rounded. Known suffix tokens and model parameters are required. Four projected tokens are buffered. Max error is over finite per-row absolute maxima. Nonfinite estimates count as incorrect. Identical refers to the observed input pair, before inversion. Sign zero predicts positive.",
    }


if __name__ == "__main__":
    k.t.setup()
    print(json.dumps(main(), sort_keys=True, allow_nan=False))

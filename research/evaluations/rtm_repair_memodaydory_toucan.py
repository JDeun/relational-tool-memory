"""TOUCAN. Keep a signal in one recurrent coordinate and audit collateral changes."""

import json
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_kestrel as e
import torch

k = e.k
SEEDS = tuple(range(1858101, 1858107))
LAGS = (0, 3, 6, 12, 24)
MODES = ("none", "once", "overwrite", "project", "direct")
A = 1 / 1024
OUTPUTS = ("state", "attention", "output")


def sign(value):
    return torch.where(value < 0, -1, 1)


def fit_sign(embedding):
    x = embedding[[13, 14]]
    y = x.new_tensor([-1, 1])
    head = x.T @ torch.linalg.solve(x @ x.T, y)
    if not torch.allclose(x @ head, y, atol=1e-10, rtol=0):
        raise ArithmeticError("token fit failed")
    return head


def inputs(prefixes, seed):
    return e.tokens(prefixes, seed, 8, 24, tuple(range(13)))


def choose(stack, ids):
    # Include the signal step, exclude all earlier states.
    energies = [
        cache.state.flatten(1).square().mean(0)
        for _, cache in e.stream(stack, ids, range(ids.size(1) - 1))
    ]
    mean = torch.stack(energies).mean(0)
    if mean.shape != (24,) or not bool(torch.isfinite(mean).all()):
        raise ArithmeticError("invalid recurrent matrix")
    return int(mean.argmin()), mean


def edit(state, index, s, projection):
    """Return a fresh matrix and audit local distance on the same input."""
    x = state.flatten(1)[:, index]
    target = s.to(x.dtype) * A
    y = torch.where(s * x >= A, x, target) if projection else target
    if projection and bool(((y - x).abs() > (target - x).abs()).any()):
        raise ArithmeticError("half-space projection increased local distance")
    updated = state.flatten(1).clone()
    updated[:, index] = y
    return updated.reshape_as(state), {
        "attempts": len(s),
        "changes": int((x != y).sum()),
        "edit_sq": float((x - y).square().sum()),
        "same_input_overwrite_sq": float((x - target).square().sum()),
    }


class Frame(NamedTuple):
    state: torch.Tensor
    attention: torch.Tensor
    output: torch.Tensor
    prediction: torch.Tensor
    writes: dict


def step(net, prev, x, head, index, mode, lag, external):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "direct" and lag == 0:
        external = x @ head >= 0
    if mode != "direct" and external is not None:
        raise ValueError("external bit not permitted")
    writing = mode in ("overwrite", "project") or (mode == "once" and lag == 0)
    if writing:
        # Recover from the old coordinate before the ordinary update.
        s = sign(x @ head) if lag == 0 else sign(prev.state.flatten(1)[:, index])
    count = Counter()
    cache, u, q = k.g.project(net, prev, x, count)
    costs = {
        "attempts": 0,
        "changes": 0,
        "edit_sq": 0.0,
        "same_input_overwrite_sq": 0.0,
    }
    if writing:
        state, costs = edit(cache.state, index, s, mode == "project")
        cache = cache._replace(state=state)
    # emit's h=4 switch skips just the following MLP. Both calls use net 0.
    attention = k.g.emit(net, 4, x, u, q, cache.state, count)
    output = k.g.emit(net, 0, x, u, q, cache.state, count)
    if mode == "direct":
        pred = external.long() * 2 - 1
    else:
        pred = sign(cache.state.flatten(1)[:, index])
    return cache, external, Frame(cache.state, attention, output, pred, costs)


def stream(stack, ids, head, index, mode):
    net = stack.nets[0]
    embed = stack.ctx.net.w["model.embed_tokens.weight"]
    initial = k.t.expand(stack.prev[0], len(ids))
    prev, _, _ = k.g.project(net, initial, embed[ids[:, 0]], Counter())
    external = None
    for lag, word in enumerate(ids[:, 1:].T):
        prev, external, frame = step(
            net, prev, embed[word], head, index, mode, lag, external
        )
        yield frame


def accuracy(pred, answer):
    hits = pred == answer
    return {
        "rows": len(answer),
        "hits": int(hits.sum()),
        "pairs": len(answer) // 2,
        "both": int(hits.reshape(-1, 2).all(1).sum()),
    }


def distances(frame, reference):
    result = {}
    for key in OUTPUTS:
        d = (getattr(frame, key) - getattr(reference, key)).flatten(1)
        if not bool(torch.isfinite(d).all()):
            raise ArithmeticError("nonfinite deviation")
        result[key + "_sq"] = float(d.square().sum())
        result[key + "_max_abs"] = float(d.abs().max())
        result[key + "_changed_rows"] = int((d != 0).any(-1).sum())
    return result


def compare(runs, answer):
    # Only the scoring code sees the other paths or the signal labels.
    cumulative = {m: Counter() for m in MODES}
    rows = {}
    for lag, frames in enumerate(zip(*(runs[m] for m in MODES), strict=True)):
        item = {}
        for mode, frame in zip(MODES, frames, strict=True):
            d = distances(frame, frames[0])
            if mode == "direct" and any(d.values()):
                raise ArithmeticError("external-bit control changed the stack")
            cumulative[mode].update(frame.writes)
            cumulative[mode].update(
                {"cumulative_" + name + "_sq": d[name + "_sq"] for name in OUTPUTS}
            )
            if lag in LAGS:
                item[mode] = {
                    **accuracy(frame.prediction, answer),
                    **d,
                    **cumulative[mode],
                    "step_changes": frame.writes["changes"],
                    "step_edit_sq": frame.writes["edit_sq"],
                }
        if lag in LAGS:
            rows[str(lag)] = item
    return rows


@torch.no_grad()
def audit(seed):
    stack = k.t.make(seed)
    embedding = stack.ctx.net.w["model.embed_tokens.weight"]
    head = fit_sign(embedding)
    index, energies = choose(stack, inputs(e.g.TRAIN, seed + 100))
    ids = inputs(e.g.TEST, seed + 200)
    runs = {m: stream(stack, ids, head, index, m) for m in MODES}
    answer = torch.where(ids[:, 1] == 13, -1, 1)
    return {
        "seed": seed,
        "coordinate": index,
        "training_mean_sq": float(energies[index]),
        "lags": compare(runs, answer),
    }


def combine(rows):
    out = {}
    for key in rows[0]:
        operation = max if key.endswith("_max_abs") else sum
        out[key] = operation(z[key] for z in rows)
    return out


def summary(cases):
    totals = {}
    for lag in map(str, LAGS):
        rows = [case["lags"][lag] for case in cases]
        totals[lag] = {m: combine([row[m] for row in rows]) for m in MODES}
        fields = (
            "edit_sq",
            "state_sq",
            "output_sq",
            "cumulative_state_sq",
            "cumulative_output_sq",
        )
        totals[lag]["projection_lower_networks"] = {
            key: sum(row["project"][key] < row["overwrite"][key] for row in rows)
            for key in fields
        }
    return totals


def evaluate():
    cases = [audit(seed) for seed in SEEDS]
    return {
        "margin": A,
        "train_prefix": e.g.TRAIN,
        "test_prefix": e.g.TEST,
        "external_bits_per_row": {m: int(m == "direct") for m in MODES},
        "summary": summary(cases),
        "cases": cases,
    }


if __name__ == "__main__":
    k.t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )

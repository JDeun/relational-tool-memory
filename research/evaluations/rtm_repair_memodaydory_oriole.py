"""ORIOLE. Restore a repurposed coordinate before the next ordinary update."""

import json
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_toucan as t
import torch

k = t.k
SEEDS = range(1864101, 1864107)
LAGS = (0, 3, 8, 16)
DTYPES = {
    "FP64": torch.float64,
    "FP32": torch.float32,
    "BF16": torch.bfloat16,
    "zero": None,
}
VARIANTS = ("keep", "remove", "reverse")
TOL = 1e-10


class Frame(NamedTuple):
    prediction: torch.Tensor
    states: dict
    cost: dict


def inputs(prefixes, seed):
    return t.e.tokens(prefixes, seed, 8, max(LAGS), tuple(range(13)))


def put(state, index, value):
    # Copy for isolated measurements. Only one coordinate is overwritten.
    x = state.flatten(1).clone()
    x[:, index] = value
    return x.reshape_as(state)


def encode(state, index, sign, mode, variant):
    old = state.flatten(1)[:, index]
    dtype = DTYPES[mode]
    # A strided view here would keep the entire original matrix alive.
    saved = old.to(dtype=dtype, copy=True) if dtype is not None else None
    target = sign.to(old.dtype) * t.A if variant != "remove" else torch.zeros_like(old)
    edited = put(state, index, target)
    return (
        edited,
        saved,
        {
            "writes": len(old),
            "changes": int((old != target).sum()),
            "write_sq": float((old - target).square().sum()),
            "saved_scalars": len(old) if saved is not None else 0,
        },
    )


def restore(state, index, saved):
    return put(state, index, 0.0 if saved is None else saved.to(state.dtype))


def step(stack, prev, x):
    count = Counter()
    new = []
    for site, net, prior in zip(k.SITES, stack.nets, prev, strict=True):
        cache, u, q = k.g.project(net, prior, x, count)
        new.append(cache)
        x = k.g.emit(net, site, x, u, q, cache.state, count)
    return tuple(new), x


def snapshot(ordinary, restored, hidden):
    # Diagnostic only. The next transition receives the encoded matrix.
    return {
        "ordinary0": ordinary[0].state,
        "state0": restored,
        "state2": ordinary[1].state,
        "state4": ordinary[2].state,
        "tail0": ordinary[0].tail,
        "tail2": ordinary[1].tail,
        "tail4": ordinary[2].tail,
        "hidden": hidden,
    }


def stream(stack, ids, head, index, mode, variant="keep"):
    if mode not in (*DTYPES, "none", "direct") or variant not in VARIANTS:
        raise ValueError("bad intervention")
    if mode not in DTYPES and variant != "keep":
        raise ValueError("controls have no encoded coordinate")
    table = stack.ctx.net.w["model.embed_tokens.weight"]
    prev = tuple(k.t.expand(c, len(ids)) for c in stack.prev)
    prev, _ = step(stack, prev, table[ids[:, 0]])
    saved = external = None
    total = Counter(
        dict.fromkeys(
            (
                "writes",
                "changes",
                "write_sq",
                "saved_scalars",
                "restores",
                "restore_sq",
                "sign_reads",
                "aux_loads",
                "bit_writes",
            ),
            0,
        )
    )
    for lag, word in enumerate(ids[:, 1:].T):
        x = table[word]
        if mode in DTYPES:
            if lag == 0:
                bit = t.sign(x @ head)
                if variant == "reverse":
                    bit = -bit
            else:
                # The only signal available here is in the old matrix.
                stored = prev[0].state
                bit = t.sign(stored.flatten(1)[:, index])
                clean = restore(stored, index, saved)
                total["restores"] += len(ids)
                total["sign_reads"] += len(ids)
                total["aux_loads"] += len(ids) if saved is not None else 0
                total["restore_sq"] += float((stored - clean).square().sum())
                prev = (prev[0]._replace(state=clean), *prev[1:])
        elif mode == "direct" and lag == 0:
            external = x @ head >= 0
            total["bit_writes"] += len(ids)
        ordinary, hidden = step(stack, prev, x)
        if mode in DTYPES:
            encoded, saved, cost = encode(ordinary[0].state, index, bit, mode, variant)
            total.update(cost)
            prev = (ordinary[0]._replace(state=encoded), *ordinary[1:])
        else:
            prev = ordinary
        if lag in LAGS:
            prediction = (
                external.long() * 2 - 1
                if mode == "direct"
                else t.sign(prev[0].state.flatten(1)[:, index])
            )
            decoded = (
                restore(prev[0].state, index, saved)
                if mode in DTYPES
                else prev[0].state
            )
            yield (
                lag,
                Frame(prediction, snapshot(ordinary, decoded, hidden), dict(total)),
            )


def distances(frame, ref):
    metrics = {}
    failed = torch.zeros(len(frame.prediction), dtype=torch.bool)
    for key, tensor in frame.states.items():
        delta = (tensor - ref.states[key]).abs().flatten(1).amax(-1)
        if not bool(torch.isfinite(delta).all()):
            raise ArithmeticError("nonfinite error")
        bad = delta > TOL
        metrics[key + "_max_abs"] = float(delta.max())
        metrics[key + "_failed"] = int(bad.sum())
        failed |= bad
    metrics["any_failed"] = int(failed.sum())
    return metrics


def name(mode, variant):
    return mode if variant == "keep" else mode + "_" + variant


@torch.no_grad()
def audit(seed):
    stack = k.t.make(seed)
    head = t.fit_sign(stack.ctx.net.w["model.embed_tokens.weight"])
    index, energy = t.choose(stack, inputs(t.e.g.TRAIN, seed + 100))
    ids = inputs(t.e.g.TEST, seed + 200)
    specs = [
        ("none", "keep"),
        ("direct", "keep"),
        *((m, v) for m in DTYPES for v in VARIANTS),
    ]
    paths = [stream(stack, ids, head, index, m, v) for m, v in specs]
    truth = torch.where(ids[:, 1] == 13, -1, 1)
    results = {}
    for group in zip(*paths, strict=True):
        lag, reference = group[0]
        frames = {}
        rows = {}
        for (mode, variant), (when, frame) in zip(specs, group, strict=True):
            if when != lag:
                raise ArithmeticError("misaligned trajectories")
            comparison = distances(frame, reference)
            if mode == "direct" and any(comparison.values()):
                raise ArithmeticError("external control altered a native state")
            row = {**t.accuracy(frame.prediction, truth), **comparison, **frame.cost}
            if variant == "keep":
                frames[mode] = frame
            else:
                same_format = distances(frame, frames[mode])
                row["ablation_failed"] = same_format["any_failed"]
                row["ablation_max_abs"] = max(
                    v for key, v in same_format.items() if key.endswith("_max_abs")
                )
                row["prediction_changes"] = int(
                    (frame.prediction != frames[mode].prediction).sum()
                )
            rows[name(mode, variant)] = row
        results[str(lag)] = rows
    return {
        "seed": seed,
        "index": index,
        "energy": float(energy[index]),
        "lags": results,
    }


def main():
    cases = [audit(s) for s in SEEDS]
    summary = {}
    for lag in map(str, LAGS):
        rows = [r["lags"][lag] for r in cases]
        summary[lag] = {key: t.combine([r[key] for r in rows]) for key in rows[0]}
    return {
        "cases": cases,
        "summary": summary,
        "tolerance": TOL,
        "margin": t.A,
        "auxiliary_bits_per_row": {
            "none": 0,
            "direct": 1,
            "FP64": 64,
            "FP32": 32,
            "BF16": 16,
            "zero": 0,
        },
        "scope": "ordinary0 is the pre-write matrix after updating. state0 is the current matrix restored from storage for scoring only. Other states and tails and the final residual are on the actual forward path. Errors are against no write. Ablation errors are against the same storage format. Remove writes zero. Reverse flips only the initial sign. Zero replaces the saved ordinary value with zero. A zero sign is read as positive.",
        "costs": "Cumulative coordinate operations through each lag. Restores exclude diagnostic snapshots. One logical scalar per row is saved at each write except with zero substitution. Only the external control carries a separate bit. Counters exclude temporary tensor copies and do not measure time or peak memory.",
    }


if __name__ == "__main__":
    k.t.setup()
    print(json.dumps(main(), sort_keys=True, allow_nan=False))

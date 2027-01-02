"""EUROPIUM. Write to the oldest convolution tap and follow actual saved states."""

import json
from collections import Counter

import rtm_repair_memodaydory_titanium as t
import torch

SEEDS = (1733101, 1733102, 1733103)
ROWS = 32
TOKENS = (4, 5, 6, 7)
TOL = 1e-10


def channels(net):
    """Order follows the packed value, key, query projection."""
    c = net.c
    steps = c["linear_num_householder"]
    value = steps * c["linear_num_value_heads"] * c["linear_value_head_dim"]
    query = c["linear_num_key_heads"] * c["linear_key_head_dim"]
    both = value + steps * query
    return {
        "q": slice(both, both + query),
        "k": slice(value, both),
        "v": slice(0, value),
    }


def write(previous, span, noise):
    """The packed prefix may be an expanded view. Keep the source unchanged."""
    tail = previous.tail.clone()
    if (
        tail.shape[1] != 3
        or tail[:, 0, span].shape != noise.shape
        or noise.dtype != t.DT
    ):
        raise ValueError(
            "expected one FP64 write per row into the oldest of three taps"
        )
    tail[:, 0, span] += noise
    return previous._replace(tail=tail)


def advance(stack, previous, token):
    x = stack.ctx.net.w["model.embed_tokens.weight"][token].expand(
        len(previous[0].state), -1
    )
    counts = Counter()
    current = []
    for site, net, prior in zip(t.SITES, stack.nets, previous, strict=True):
        saved, u, q = t.g.project(net, prior, x, counts)
        x = t.g.emit(net, site, x, u, q, saved.state, counts)
        current.append(saved)
    return tuple(current), x


def rollout(stack, previous, tokens=TOKENS):
    steps = []
    for token in tokens:
        previous, output = advance(stack, previous, token)
        steps.append((previous, output))
    return steps


def summarize(errors):
    if not torch.isfinite(errors).all():
        raise ArithmeticError("non-finite deviation")
    return {"rows": int((errors > TOL).sum()), "max_abs": float(errors.max())}


def error(a, b):
    return (a - b).abs().flatten(1).amax(1)


def compare(clean, changed, index):
    states, plain = clean
    altered, actual = changed
    deviations = torch.stack(
        [
            torch.stack((error(a.state, b.state), error(a.tail, b.tail)))
            for a, b in zip(states, altered, strict=True)
        ]
    )
    others = [i for i in range(len(states)) if i != index]
    return {
        "output": summarize(error(plain, actual)),
        "state": summarize(deviations[index, 0]),
        "tail": summarize(deviations[index, 1]),
        "others": summarize(deviations[others].amax((0, 1))),
        "stored": summarize(deviations.amax((0, 1))),
        "layers": {
            str(site): {"state": summarize(state), "tail": summarize(tail)}
            for site, (state, tail) in zip(t.SITES, deviations, strict=True)
        },
    }


@torch.no_grad()
def audit(seed):
    stack = t.make(seed)
    previous = tuple(t.expand(prior, ROWS) for prior in stack.prev)
    clean = rollout(stack, previous)
    rng = torch.Generator().manual_seed(seed * 100 + 31)
    records = []
    for channel, span in channels(stack.nets[0]).items():
        width = span.stop - span.start
        # Match perturbations across sites. No downstream restoration or replay.
        noise = torch.randn(ROWS, width, generator=rng, dtype=t.DT) / 4
        for index, site in enumerate(t.SITES):
            if channels(stack.nets[index])[channel] != span:
                raise ValueError("incompatible channel layout")
            altered = list(previous)
            altered[index] = write(previous[index], span, noise)
            steps = [
                compare(base, changed, index)
                for base, changed in zip(clean, rollout(stack, altered), strict=True)
            ]
            records.append(
                {
                    "site": site,
                    "channel": channel,
                    "width": width,
                    "write_max_abs": float(noise.abs().max()),
                    "steps": steps,
                }
            )
    return {"seed": seed, "rows": ROWS, "tol": TOL, "tokens": TOKENS, "cases": records}


if __name__ == "__main__":
    t.setup()
    print(json.dumps([audit(seed) for seed in SEEDS], sort_keys=True, allow_nan=False))

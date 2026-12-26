"""MAGPIE. Carry three conditional evidence counts in a layer-zero matrix."""

import json
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_kittiwake as k
import torch

SEEDS = range(1861101, 1861107)
LAGS = (0, 3, 12)
STEP = 1 / 1024
EDIT = 1
TOL = 1e-10


class Trial(NamedTuple):
    tokens: torch.Tensor
    hidden: torch.Tensor


def sample(seed, n, start):
    """Generate all evidence before the requested condition is revealed."""
    rng = torch.Generator().manual_seed(seed)
    hidden = 2 * torch.randint(2, (n, 3), generator=rng) - 1
    noise = 1 - 2 * (torch.randint(4, (n, 9), generator=rng) == 0).long()
    reports = hidden.repeat(1, 3) * noise
    prefix = torch.randint(start, start + 8, (n, 1), generator=rng)
    suffix = torch.randint(13, (n, 12), generator=rng)
    return Trial(torch.cat([prefix, 13 + (reports > 0).long(), suffix], 1), hidden)


def damaged(tokens):
    result = tokens.clone()
    result[:, 1 + EDIT] = 27 - result[:, 1 + EDIT]
    return result


def fit_sign(net):
    emb = net.w["model.embed_tokens.weight"][[13, 14]]
    return emb.T @ torch.linalg.solve(emb @ emb.T, k.u.SIGNS[k.CONFLICT, 0])


def observation(net, words, head):
    values = net.w["model.embed_tokens.weight"][words] @ head
    if not bool((values.abs() > 0).all()):
        raise ValueError("zero token projection")
    return values.sign()


def slots(cache, idx):
    return cache.state.flatten(1)[:, idx]


def patch(cache, idx, values):
    flat = cache.state.flatten(1).clone()
    flat[:, idx] = values
    return cache._replace(state=flat.view_as(cache.state))


def advance(stack, cache, word):
    emb = stack.ctx.net.w["model.embed_tokens.weight"][word]
    return k.g.project(stack.nets[0], cache, emb, Counter())[0]


def choose(stack, tokens):
    cache = k.t.expand(stack.prev[0], len(tokens))
    energy = torch.zeros(24, dtype=k.DT)
    for word in tokens.T:
        cache = advance(stack, cache, word)
        energy += cache.state.flatten(1).square().mean(0)
    return energy.argsort(stable=True)[:3]


class Tape(NamedTuple):
    snapshots: dict
    checkpoint: object
    attempts: int
    changed: int


def stream(stack, tokens, head, idx, mode, checkpoint=None):
    """Before each step, read only the three cells of the previous state."""
    net = stack.nets[0]
    if mode not in ("clean", "once", "guard"):
        raise ValueError("bad mode")
    if checkpoint is None:
        cache = advance(stack, k.t.expand(stack.prev[0], len(tokens)), tokens[:, 0])
        start = 0
        if mode != "clean":
            cache = patch(cache, idx, torch.zeros((len(tokens), 3), dtype=k.DT))
    else:
        cache, start = checkpoint, EDIT
    saved = checkpoint
    snapshots = {}
    attempts = changed = 0
    for pos in range(start, tokens.size(1) - 1):
        if pos == EDIT:
            saved = cache
        word = tokens[:, 1 + pos]
        write = mode == "guard" or (pos < 9 and mode == "once")
        if write:
            values = slots(cache, idx)
            if pos < 9:
                values[:, pos % 3] += STEP * observation(net, word, head)
        cache = advance(stack, cache, word)
        if write:
            attempts += values.numel()
            changed += int((slots(cache, idx) != values).sum())
            cache = patch(cache, idx, values)
        if pos - 8 in LAGS:
            snapshots[pos - 8] = cache
    return Tape(snapshots, saved, attempts, changed)


def classify(values):
    return torch.where(values < 0, -1, 1)


def metrics(pred, truth):
    hits = pred == truth
    return {
        "hits": int(hits.sum()),
        "joint": int(hits.all(-1).sum()),
        "each": hits.sum(0).tolist(),
    }


def gap(a, b):
    d = (a - b).abs()
    if not bool(torch.isfinite(d).all()):
        raise ArithmeticError("nonfinite difference")
    return float(d.max())


def compare(a, b, idx):
    rows = (a.state - b.state).abs().flatten(1).amax(1)
    return {
        "state": gap(a.state, b.state),
        "tail": gap(a.tail, b.tail),
        "over_tolerance": int((rows > TOL).sum()),
        "slot": gap(slots(a, idx), slots(b, idx)),
        "prediction": int((classify(slots(a, idx)) != classify(slots(b, idx))).sum()),
    }


def edit_count(cache, idx, delta):
    values = slots(cache, idx)
    values[:, EDIT % 3] += delta * STEP
    return patch(cache, idx, values)


def audit(seed):
    stack = k.t.make(seed)
    head = fit_sign(stack.nets[0])
    train = sample(seed + 100, 128, 16)
    idx = choose(stack, train.tokens)
    tokens, truth = sample(seed + 200, 256, 24)
    other = damaged(tokens)
    signs = observation(stack.nets[0], tokens[:, 1:10], head)
    delta = signs[:, EDIT] - observation(stack.nets[0], other[:, 1 + EDIT], head)
    direct = signs.reshape(len(tokens), 3, 3).sum(1)
    paths = {
        mode: stream(stack, tokens, head, idx, mode)
        for mode in ("clean", "once", "guard")
    }
    guard = paths["guard"]
    faulty = stream(stack, other, head, idx, "guard")
    # Start before the damaged report, never from a clean suffix snapshot.
    correct = stream(stack, tokens, head, idx, "guard", faulty.checkpoint)
    withdraw = stream(stack, other, head, idx, "guard", correct.checkpoint)
    reapply = stream(stack, tokens, head, idx, "guard", withdraw.checkpoint)
    rows = {}
    for lag in LAGS:
        native = paths["clean"].snapshots[lag]
        reference = guard.snapshots[lag]
        damaged_state = faulty.snapshots[lag]
        changed = edit_count(damaged_state, idx, delta)
        undone = edit_count(changed, idx, -delta)
        redone = edit_count(undone, idx, delta)
        values = {m: slots(path.snapshots[lag], idx) for m, path in paths.items()}
        values.update(
            direct=direct,
            last=signs[:, -3:],
            opposite=-values["guard"],
            damaged=slots(damaged_state, idx),
            corrected=slots(changed, idx),
        )
        decisions = {m: classify(v) for m, v in values.items()}
        before = decisions["damaged"] == truth
        after = decisions["corrected"] == truth
        checks = {}
        for mode, triple in (
            ("counts", (changed, undone, redone)),
            ("replay", tuple(z.snapshots[lag] for z in (correct, withdraw, reapply))),
        ):
            checks[mode] = {
                name: compare(cache, target, idx)
                for name, cache, target in zip(
                    ("correct", "withdraw", "reapply"),
                    triple,
                    (reference, damaged_state, reference),
                    strict=True,
                )
            }
        rows[lag] = {
            "metrics": {m: metrics(p, truth) for m, p in decisions.items()},
            "guard_direct": gap(values["guard"] / STEP, direct),
            "direct_mismatches": int((decisions["guard"] != decisions["direct"]).sum()),
            "drift": {
                m: gap(native.state, p.snapshots[lag].state) for m, p in paths.items()
            },
            "fix": int((after & ~before).sum()),
            "loss": int((before & ~after).sum()),
            "unrelated": int(
                (
                    decisions["damaged"][:, [0, 2]] != decisions["corrected"][:, [0, 2]]
                ).sum()
            ),
            "checks": checks,
        }
    return {
        "slots": idx.tolist(),
        "rows": rows,
        "writes": {m: [p.attempts, p.changed] for m, p in paths.items()},
        "initial_zero_writes": len(tokens) * 3,
        "suffix_replay_steps": tokens.size(1) - 1 - EDIT,
    }


if __name__ == "__main__":
    k.t.setup()
    with torch.no_grad():
        print(json.dumps({s: audit(s) for s in SEEDS}, sort_keys=True, allow_nan=False))

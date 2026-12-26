"""GUDGEON. Transport the difference of two soft reads through two positions."""

import numpy as np
import rtm_repair_memodaydory_gudgeon_policy as policy
import torch
from rtm_repair_memodaydory_gaff_ops import operator, unit


def same(x, y):
    return (
        x.dtype == y.dtype
        and x.shape == y.shape
        and x.numpy().tobytes() == y.numpy().tobytes()
    )


def exchange(x, p, w, idx, d, forced):
    """Return the edited B branch and a closed-form pre-suffix two-row read."""
    i, j = idx.unbind(1)
    if (i == j).any():
        raise ValueError("Collision in transport")
    rows = torch.arange(len(x))
    v = unit(x) @ d
    signal = ((p[:, 1] - p[:, 0]) * v).sum(1)
    g = p[rows, 0, i] - p[rows, 0, j]
    delta = (signal * g / (g.square() + 1 / 64)).clamp(-0.5, 0.5)
    delta = delta.masked_fill(forced, 0)
    u = x[rows, i].norm(dim=-1)
    t = x[rows, j].norm(dim=-1)
    changed = x.clone()
    keep = ~forced
    changed[rows[keep], i[keep]] += (delta[keep] * u[keep])[:, None] * d
    changed[rows[keep], j[keep]] -= (delta[keep] * t[keep])[:, None] * d
    base = torch.bmm(w, x)
    gain = w[rows, :, i] * u[:, None] - w[rows, :, j] * t[:, None]
    both = base + (gain * delta[:, None])[..., None] * d
    return changed, torch.stack((base, both), 1), delta


def select(available, roles):
    return available[torch.arange(len(roles))[:, None], roles]


def agreement(x, y):
    return bool((x - y).abs().max() <= 1e-4 * x.abs().max().clamp_min(1))


def run_suffix(net, x, w):
    from rtm_repair_memodaydory_gudgeon_read import suffix

    batches = [suffix(net, x[i : i + 8], w[i : i + 8]) for i in range(0, len(x), 8)]
    return tuple(torch.cat(parts) for parts in zip(*batches, strict=True))


def replay(h, info, states, cache):
    """Rebuild one mode from its paired evidence. Reuse immutable branch states."""
    old = states[256:]
    tools = np.asarray(h["tools"])
    mask = torch.from_numpy((tools[:, None] == 0) & (np.arange(2) == 0))

    def rebuild(revised):
        table = policy.memory(policy.revise(h) if revised else h)
        if not np.array_equal(table[:, :, 1:], info[256:, :, 1:]):
            raise ValueError("Other evidence changed")
        changed = table[:, :, 0] != info[256:, :, 0]
        if not np.array_equal(changed, mask.numpy() & revised):
            raise ValueError("Revision scope changed")
        return select(old, torch.from_numpy(table[:, :, 0]))

    initial = select(old, torch.from_numpy(info[256:, :, 0]))
    new, undo, again = rebuild(True), rebuild(False), rebuild(True)
    cache.update(
        edited=mask.numpy(),
        editNew=new.numpy(),
        editUndo=undo.numpy(),
        editAgain=again.numpy(),
    )
    return {
        "otherStates": same(initial[~mask], new[~mask]),
        "changedStates": not same(initial[mask], new[mask]),
        "restoredStates": same(initial, undo),
        "reappliedStates": same(new, again),
    }


def live_revision(net, h, x, p, w, idx, d, forced):
    """Replay actual writes on tool zero, independently of the cached mode gather."""
    rows = np.flatnonzero(np.asarray(h["tools"]) == 0)
    if len(rows) != 32:
        raise ValueError("Wrong size for the replay tool")
    old = x[rows]

    def compute(change):
        role = policy.memory(policy.revise(h) if change else h)[rows, 0, 0]
        off = forced[rows] | ~torch.from_numpy(role).bool()
        write, _, _ = exchange(old, p[rows], w[rows], idx[rows], d, off)
        after, _ = run_suffix(net, write, w[rows])
        return write, after

    a, b, undo, redo = (compute(change) for change in (False, True, False, True))
    return {
        "liveWriteChanged": not same(a[0], b[0]),
        "liveStateChanged": not same(a[1], b[1]),
        "liveRestored": all(same(x0, x1) for x0, x1 in zip(a, undo, strict=True)),
        "liveReapplied": all(same(x0, x1) for x0, x1 in zip(b, redo, strict=True)),
    }


@torch.no_grad()
def capture(checkpoint, prompts, histories, train):
    from rtm_repair_memodaydory_gudgeon_read import extract

    torch.use_deterministic_algorithms(True)
    net, cache = extract(checkpoint, prompts, train)
    features = torch.from_numpy(cache["features"])
    mask = torch.from_numpy(cache["mask"])
    if features.shape[:2] != (4, 512) or features.shape[-1] != 3072:
        raise ValueError("Incorrect GUDGEON prefix shape")
    info = np.concatenate([policy.memory(h) for h in histories])
    if info.shape != (512, 2, 15) or not np.all(info[:, :, 0].sum(1) == 1):
        raise ValueError("Expected two distinctive source policies")
    cache["info"] = info
    parts = torch.tensor(train["parts"], dtype=features.dtype)
    scores = []
    for k, level in enumerate(features):
        values, attention, q, v = policy.train(level, mask, parts)
        scores.append(values)
        cache[f"query{k}"] = q.numpy()
        cache[f"values{k}"] = v.numpy()
        cache[f"weights{k}"] = attention.numpy()
    cache["scores"] = torch.stack(scores).numpy()
    x = features[1]
    p = torch.from_numpy(cache["weights1"])
    axis = unit(torch.from_numpy(cache["values1"])[:, 0])
    if not axis.norm() > 0:
        raise ValueError("Missing learned source axis")
    idx = policy.distinct(p, mask)
    avg = mask.float() / mask.sum(1, keepdim=True)
    w = torch.stack((p[:, 0], avg), 1)
    forced = operator(scores[1][:, 2:]).constant
    changed, closed, delta = exchange(x, p, w, idx, axis, forced)
    # Measure each text once per possible source, never copy an answer across rows.
    # Branch A is unedited. No override row needs an extra B write.
    plain, fold_a = run_suffix(net, x, w)
    native = plain.clone()
    fold_b = fold_a.clone()
    active = ~forced
    if active.any():
        full, fold = run_suffix(net, changed[active], w[active])
        native[active] = full
        fold_b[active] = fold
    states = torch.stack((plain, native), 1)
    folded = torch.stack((fold_a, fold_b), 1)
    pairweights = torch.cat((p[:, :2], avg[:, None]), 1)
    cache.update(
        chosen=torch.bmm(pairweights, x).numpy(),
        post=torch.bmm(pairweights, features[2]).numpy(),
        closed=closed.numpy(),
        branches=states.numpy(),
        folded=folded.numpy(),
        indices=idx.numpy(),
        delta=delta.numpy(),
        forced=forced.numpy(),
    )
    checks = replay(histories[1], info, states, cache)
    checks.update(
        live_revision(
            net, histories[1], x[256:], p[256:], w[256:], idx[256:], axis, forced[256:]
        )
    )
    checks.update(
        closedAgreement=agreement(torch.bmm(w, changed), closed[:, 1]),
        foldAgreement=agreement(states, folded),
        forcedUntouched=same(changed[forced], x[forced]),
        overrideSkipped=bool(forced[256:].any()),
        actualWrite=bool((delta[256:] != 0).any()),
        positionsDistinct=bool((idx[:, 0] != idx[:, 1]).all()),
    )
    return cache, checks

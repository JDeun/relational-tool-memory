"""CANARY. Predict whether a count-only edit also restores the full matrix."""

import json

import rtm_repair_memodaydory_magpie as m
import torch

SEEDS = range(1867101, 1867107)
LAGS = (0, 3, 6, 12, 18, 24)
LOCAL = 4


def sample(seed, n, start):
    rng = torch.Generator().manual_seed(seed)
    hidden = 2 * torch.randint(2, (n, 3), generator=rng) - 1
    noise = 1 - 2 * (torch.randint(8, (n, 9), generator=rng) == 0).long()
    reports = hidden.repeat(1, 3) * noise
    prefix = torch.randint(start, start + 8, (n, 1), generator=rng)
    suffix = torch.randint(13, (n, 24), generator=rng)
    return m.Trial(torch.cat((prefix, 13 + (reports > 0).long(), suffix), 1), hidden)


def step(stack, old, pos, word, head, idx):
    values = m.slots(old, idx)
    if pos < 9:
        values[:, pos % 3] += m.STEP * m.observation(stack.nets[0], word, head)
    return m.patch(m.advance(stack, old, word), idx, values)


def replay(stack, tokens, head, idx):
    prev = m.k.t.expand(stack.prev[0], len(tokens))
    cache = m.advance(stack, prev, tokens[:, 0])
    cache = m.patch(cache, idx, torch.zeros((len(tokens), 3), dtype=m.k.DT))
    snapshots = {}
    for pos, word in enumerate(tokens[:, 1:].T):
        if pos == m.EDIT:
            checkpoint = cache
        cache = step(stack, cache, pos, word, head, idx)
        if pos - 8 in LAGS:
            snapshots[pos - 8] = cache
    return checkpoint, snapshots


def linear(delta, decay, beta, key, idx, difference):
    """Transport the difference and impose the protected counter differences."""
    out = delta * decay.exp()[..., None, None]
    for k, b in zip(key.unbind(1), beta.reshape(key.shape[:-1]).unbind(1), strict=True):
        projection = (out * k[..., None]).sum(-2)
        out = out - k[..., None] * (b[..., None] * projection).unsqueeze(-2)
    flat = out.flatten(1)
    flat[:, idx] = difference
    return flat.reshape_as(delta)


def derive(stack, checkpoint, damaged, replacement, head, idx):
    # Inputs include only the pre-edit checkpoint, delivered history and
    # revised token. Neither the reference state nor truth is available here.
    net = stack.nets[0]
    old = new = checkpoint
    for pos in range(m.EDIT, m.EDIT + LOCAL):
        word = damaged[:, 1 + pos]
        fresh = replacement if pos == m.EDIT else word
        old = step(stack, old, pos, word, head, idx)
        new = step(stack, new, pos, fresh, head, idx)
    if not torch.equal(old.tail, new.tail):
        raise ArithmeticError("convolution history has not converged")
    tail = old.tail
    delta = new.state - old.state
    difference = m.slots(new, idx) - m.slots(old, idx)
    amount = m.observation(net, replacement, head) - m.observation(
        net, damaged[:, 1 + m.EDIT], head
    )
    expected = torch.zeros_like(difference)
    expected[:, m.EDIT % 3] = amount * m.STEP
    if not torch.equal(difference, expected):
        raise ArithmeticError("local counter mismatch")
    results = {}
    embed = stack.ctx.net.w["model.embed_tokens.weight"]
    cache = m.k.g.cache
    for pos in range(m.EDIT + LOCAL, damaged.shape[1] - 1):
        _, value, decay, beta = cache._project(net, embed[damaged[:, 1 + pos]])
        window = torch.cat((tail, value[:, None]), 1)
        _, key, _ = cache._parts(net, window.transpose(1, 2))
        delta = linear(delta, decay, beta, key, idx, difference)
        tail = window[:, 1:].clone()
        if pos - 8 in LAGS:
            results[pos - 8] = delta
    return amount, results


def remainder(delta, idx):
    # Exclude the one coordinate restored separately by edit_count().
    out = delta.flatten(1).clone()
    out[:, idx[m.EDIT % 3]] = 0
    out = out.reshape_as(delta)
    if not bool(torch.isfinite(out).all()):
        raise ArithmeticError("invalid correction")
    return out, out.abs().flatten(1).amax(1) <= m.TOL


def repair(old, idx, amount, extra):
    one = m.edit_count(old, idx, amount)
    current = one._replace(state=one.state + extra)
    return one, current


def score(old, idx, amount, delta, target, truth):
    extra, skip = remainder(delta, idx)
    one, corrected = repair(old, idx, amount, extra)
    _, undo = repair(corrected, idx, -amount, -extra)
    _, redo = repair(undo, idx, amount, extra)
    selective = one._replace(
        state=torch.where(skip[:, None, None, None], one.state, corrected.state)
    )
    # Reference and labels are used only after deriving the corrections.
    error = (one.state - target.state).abs().flatten(1).amax(1)
    tail_error = (one.tail - target.tail).abs().flatten(1).amax(1)
    passed = (error <= m.TOL) & (tail_error <= m.TOL)
    before = m.classify(m.slots(old, idx))
    after = m.classify(m.slots(corrected, idx))
    checks = {}
    for name, cache, ref in (
        ("one", one, target),
        ("selective", selective, target),
        ("correct", corrected, target),
        ("undo", undo, old),
        ("redo", redo, target),
    ):
        check = m.compare(cache, ref, idx)
        check["unrelated"] = int(
            (m.classify(m.slots(cache, idx))[:, [0, 2]] != before[:, [0, 2]]).sum()
        )
        checks[name] = check
    return {
        "rows": len(skip),
        "predicted_skip": int(skip.sum()),
        "one_pass": int(passed.sum()),
        "one_fail": int((~passed).sum()),
        "unsafe_skip": int((skip & ~passed).sum()),
        "unnecessary_repair": int((~skip & passed).sum()),
        "delta_max_error": m.gap(delta, target.state - old.state),
        "extra_max": float(extra.abs().max()),
        "fixes": int(((before != truth) & (after == truth)).sum()),
        "losses": int(((before == truth) & (after != truth)).sum()),
        "checks": checks,
    }


def work(lag):
    replay_steps = 9 - m.EDIT + lag
    suffix = replay_steps - LOCAL
    # Cost per row for an isolated correction. Both local paths share the
    # starting checkpoint. No charge for replaying the earlier prefix.
    return {
        "replay_full_steps": replay_steps,
        "difference_full_steps": 2 * LOCAL,
        "difference_linear_steps": suffix,
        "difference_projection_steps": 2 * LOCAL + suffix,
        "replay_mul": replay_steps * 192,
        "replay_add_sub": replay_steps * 144,
        "difference_mul": (2 * LOCAL + suffix) * 192,
        "difference_add_sub": 2 * LOCAL * 144 + suffix * 120,
        "matrix_sub_after_local": 24,
        "matrix_add_for_full_repair": 24,
    }


@torch.no_grad()
def audit(seed):
    stack = m.k.t.make(seed)
    head = m.fit_sign(stack.nets[0])
    idx = m.choose(stack, sample(seed + 300, 128, 16).tokens)
    tokens, truth = sample(seed + 400, 256, 24)
    delivered = m.damaged(tokens)
    checkpoint, damaged = replay(stack, delivered, head, idx)
    amount, deltas = derive(
        stack, checkpoint, delivered, tokens[:, 1 + m.EDIT], head, idx
    )
    _, original = replay(stack, tokens, head, idx)
    return {
        "seed": seed,
        "slots": idx.tolist(),
        "checkpoint_elements": checkpoint.tail[0].numel() + checkpoint.state[0].numel(),
        "lags": {
            lag: score(damaged[lag], idx, amount, deltas[lag], original[lag], truth)
            for lag in LAGS
        },
    }


def combine(rows):
    out = {}
    for name in rows[0]:
        items = [r[name] for r in rows]
        if isinstance(items[0], dict):
            out[name] = combine(items)
        elif name in ("delta_max_error", "extra_max", "state", "tail", "slot"):
            out[name] = max(items)
        else:
            out[name] = sum(items)
    return out


def evaluate():
    cases = [audit(seed) for seed in SEEDS]
    return {
        "cases": cases,
        "summary": {lag: combine([c["lags"][lag] for c in cases]) for lag in LAGS},
        "work_per_row": {lag: work(lag) for lag in LAGS},
        "scope": "Recurrent arithmetic excludes projection, taps, sign reads, three protected writes per update, comparison and workspace. Selective correction is simulated after computing the full path for verification.",
        "tolerance": m.TOL,
    }


if __name__ == "__main__":
    m.k.t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )

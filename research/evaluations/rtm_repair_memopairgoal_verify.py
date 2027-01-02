"""R7727. Reconstruct observations, competing objectives and reversed displays."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memodrift_verify import _binary

_EPS = 1e-12
_MIX = (0.06, 0.18, 0.32, 0.44)
_FIXED = (0.2,)


def _kernel(rates):
    # Independent 12-state chain for each constant path rate.
    p = np.asarray(rates)[:, None]
    c = np.column_stack((0 * p, p * p, p))
    changes = np.stack((1 - 2 * p + c, p - c, p - c, c), axis=-1)
    mask = np.bitwise_xor.outer(np.arange(4), np.arange(4))
    hazard = (45 * np.eye(3) + 1) / 48
    kernel = np.einsum("ab,pbuw->paubw", hazard, changes[:, :, mask])
    return kernel.reshape(len(rates), 12, 12), changes


def _advance(state, kernel):
    n, k = state.shape[:2]
    blocks = state.reshape(n, k, 12).transpose(1, 0, 2)
    return (blocks @ kernel).transpose(1, 0, 2).reshape(n, k, 3, 2, 2)


def _values(post, last, changes):
    # Given the revealed left, sum over the unknown rate AND regime before
    # deciding, while retaining the two possible right-hand replies.
    mass = post.sum((1, 2))
    rows = np.arange(len(last))
    choice = last ^ (mass[rows, 1 - last] > 0.5 + _EPS)
    moved = (15 * post + post.mean(axis=2, keepdims=True)) / 16
    still, one, _, both = np.moveaxis(changes[..., None], 2, 0)
    stay = moved * still + moved[..., ::-1] * one
    flip = moved * one + moved[..., ::-1] * both
    split = mass[rows, choice] + np.maximum(stay.sum((1, 2)), flip.sum((1, 2))).sum(1)
    odd = (moved * (2 * one)).sum((1, 2))
    parity = 1 + np.maximum(odd, mass - odd).sum(1)
    record = 1 + (moved * still).sum((1, 2, 3))
    invert = odd > (0.5 + _EPS) * mass
    return split, parity, record, invert, choice, stay, flip


def _replay(start, truth, rates, goal):
    n, times, _ = truth.shape
    rows = np.arange(n)
    k = len(rates)
    kernel, changes = _kernel(rates)
    prior = np.tile(
        np.eye(4)[2 * start[:, 0] + start[:, 1], None, None, :], (1, k, 3, 1)
    ) / (3 * k)
    last = start[:, 1].copy()
    chosen = np.empty_like(truth)
    double = np.empty((n, times // 2), bool)
    reverse = np.zeros((n, times), bool)
    for t in range(0, times, 2):
        left = truth[:, t, 0]
        post = _advance(prior, kernel)[rows, :, :, left, :]
        post /= post.sum((1, 2, 3), keepdims=True)
        split, parity, record, invert, right, stay, flip = _values(post, last, changes)
        if goal in ("early", "late"):
            early = np.full(n, goal == "early")
        else:
            early = (parity if goal == "parity" else record) > split + _EPS
        double[:, t // 2] = early
        # Exactly one right observation. No second left query, even when split.
        last = truth[rows, t + (~early).astype(int), 1]
        chosen[:, t : t + 2, 0] = left[:, None]
        chosen[:, t, 1] = np.where(early, last, right)
        chosen[:, t + 1, 1] = last
        if goal in ("early", "parity"):
            reverse[:, t + 1] = early & invert[rows, last]
        prior = np.zeros((n, k, 3, 2, 2))
        late = np.flatnonzero(~early)
        if late.size:
            r, l = last[late], left[late]
            unchanged, changed = stay[late, :, :, r], flip[late, :, :, r]
            total = (unchanged + changed).sum((1, 2), keepdims=True)
            prior[late, :, :, l, r] = unchanged / total
            prior[late, :, :, 1 - l, r] = changed / total
            chosen[late, t + 1, 0] ^= changed.sum((1, 2)) / total[:, 0, 0] > 0.5 + _EPS
        now = np.flatnonzero(early)
        if now.size:
            r, l = last[now], left[now]
            matched = post[now, :, :, r]
            prior[now, :, :, l, r] = matched / matched.sum((1, 2), keepdims=True)
            # Carry the unobserved second tick forward without overwriting
            # either observed record with the predicted parity.
            prior[now] = _advance(prior[now], kernel)
    return chosen, double, reverse


def decisions(start, truth):
    s, n, t, _ = truth.shape
    pick = np.empty((s, n, t, 7, 2), np.int8)
    double = np.zeros((s, n, t // 2, 7), bool)
    reverse = np.zeros((s, n, t, 7), bool)
    for m, rates, goal in (
        (0, _MIX, "parity"),
        (1, _FIXED, "parity"),
        (2, _MIX, "record"),
        (3, _FIXED, "record"),
        (5, _MIX, "early"),
        (6, _FIXED, "late"),
    ):
        chosen, early, invert = _replay(
            start.reshape(-1, 2), truth.reshape(-1, t, 2), rates, goal
        )
        pick[:, :, :, m] = chosen.reshape(s, n, t, 2)
        double[..., m] = early.reshape(s, n, t // 2)
        reverse[..., m] = invert.reshape(s, n, t)
    pick[:, :, :, 4] = np.repeat(truth[:, :, ::2], 2, axis=2)
    double[..., 4] = True
    return {"pick": pick, "double": double, "reverse": reverse}


def recount(x, truth, pick, reverse):
    vote = np.asarray(x["vote"])
    if (
        vote.shape != (2, 4, 1024, 24)
        or vote.dtype.kind != "i"
        or vote.min() < -1
        or vote.max() > 1
    ):
        raise ValueError("Invalid R7722 votes")
    correct = pick == truth[..., None, :]
    restore = correct.all(-1).mean(1)
    parity = ((correct[..., 0] == correct[..., 1]) ^ reverse).mean(1)
    direction = np.tile([1, -1, -1, 1, -1, 1, 1, -1], 128)
    margin = np.einsum("d,mwdk->wmk", direction, vote)
    world = 2 * pick[..., 0] + pick[..., 1]
    # Reversing the displayed sign changes the credit but never the lookup world.
    target = np.where((truth[..., 0, None] == truth[..., 1, None]) ^ reverse, 1, -1)
    counts = np.stack([((world == w) * target).sum((1, 2)) for w in range(4)], axis=-1)
    response = 0.5 + np.einsum("spw,wmk->spmk", counts, margin) / (
        2048 * truth.shape[1] * truth.shape[2]
    )
    return {"restore": restore, "parity": parity, "response": response}


def verify(x, z, y):
    start = _binary(z["start"], (49, 256, 2))
    truth = _binary(z["truth"], (49, 256, 64, 2))
    result = []
    for key in ("pick", "double", "reverse"):
        if z[key].shape[0] != 49:
            raise ValueError("Unexpected scenario count")
    for i in range(0, 49, 7):
        span = slice(i, i + 7)
        fresh = decisions(start[span], truth[span])
        _check({k: z[k][span] for k in fresh}, fresh)
        result.append(recount(x, truth[span], fresh["pick"], fresh["reverse"]))
    metrics = {k: np.concatenate([r[k] for r in result]) for k in result[0]}
    _check({k: y[k] for k in metrics}, metrics)
    return metrics


def report(*, save=False):
    import rtm_repair_memopairgoal_policy as p
    import rtm_repair_memoselective_data as src

    sources = (7722, 7725, 7726)
    paths = (src.file(7722, "policy"), p.file(7725, "policy"), p.file(7726, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    metadata = {
        "run": 7727,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Condition separately on each right reply after marginalizing rates and regimes. Replay the purchased observations and recount records, parity and reversed displays.",
    }
    if save:
        p.io.save(p.file(7727, "verify"), metadata, result)
    return metadata, result


if __name__ == "__main__":
    report(save=True)

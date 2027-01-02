"""R7616. Verify a single record probe with explicit output comparisons."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofeedback_verify import _contrast, _vote


def _features(d):
    phi = np.asarray(d["testPhi"], dtype=float)
    if (
        phi.ndim != 4
        or phi.shape[:3] != (32, 3, 2)
        or not phi.shape[-1]
        or not np.isfinite(phi).all()
    ):
        raise ValueError("Invalid query or record features")
    quality = np.empty((32, 2, 8))
    margin = np.empty_like(quality)
    for i, slot in np.ndindex(32, 8):
        a, b = phi[i, 2]
        records = phi[4 * (i // 4) + slot // 2, :2, slot % 2]
        quality[i, :, slot] = np.maximum((records * a).sum(-1), (records * b).sum(-1))
        margin[i, :, slot] = (records * (a - b)).sum(-1)
    # Pick the less familiar record, with no access to the current rule.
    pick = 1 + _vote(quality[:, 1, None, :] - quality[:, 0, :, None])
    return pick, margin


def _choices(raw):
    if len(raw) != 2:
        raise ValueError("Expected two captures")
    actions = np.empty((2, 32, 8, 8, 8, 5, 5), dtype=np.int8)
    full = np.empty((2, 32, 8, 8, 8, 5), dtype=np.int8)
    rows = np.array(
        [j for j, (_, _, m, k, _) in enumerate(np.ndindex(32, 2, 2, 2, 2)) if m == k]
    ).reshape(32, 8)
    for model, r in enumerate(raw):
        base = _contrast(r, "off", (1024, 2))
        ab = _contrast(r, "logits", (8, 8, 5, 5, 1024, 2))
        pair = ab[..., 2 * rows] - ab[..., 2 * rows + 1]
        full[model] = _vote(pair[:, :, 0].transpose(3, 4, 0, 1, 2))
        pair[:, :, :4] -= base[2 * rows] - base[2 * rows + 1]
        actions[model] = _vote(pair.transpose(4, 5, 0, 1, 2, 3))
    return actions, full


def _histories(slot):
    # Keep the six foreign rules distinct even if a single output collides.
    yield 0, slot, slot
    yield 1, slot ^ 1, slot
    yield 1, slot, slot ^ 1
    for other in range(8):
        if other // 2 != slot // 2:
            yield 2, other, other


def _scores(d, actions, full, pick, margin):
    runs = np.asarray(d["runs"])
    if runs.shape != (32, 3, 3):
        raise ValueError("Unexpected execution table")
    # Sum the paired-display votes across the eight request contexts.
    votes = actions.sum(2, dtype=np.int64)
    whole = full.sum(2, dtype=np.int64)
    credit = np.zeros((2, 3, 15), dtype=np.int64)
    for i, t in np.ndindex(32, 2):
        truth = 2 * (i % 4) + t
        for cause, a, b in _histories(truth):
            first = np.full(15, pick[i, a, b], dtype=np.int64)
            first[2:5] = (1, 2, 0)
            for source, weight in enumerate((first, 2 - first)):
                previous = (a, b)[source]
                provider = 4 * (i // 4) + previous // 2
                changed = (
                    runs[provider, source, 1 + previous % 2] != runs[i, source, 1 + t]
                )
                left, right = (truth, b) if source == 0 else (a, truth)
                single = 3 + source
                action = single if changed else source + 1
                post = votes[:, i, left, right]
                signed = np.empty((2, 15), dtype=np.int64)
                signed[:, :5] = post[:, 0, action, None]
                signed[:, 1] = votes[:, i, a, b, 0, 0]
                signed[:, 5] = post[:, 0, single]
                signed[:, 6] = post[:, 0, 0]
                signed[:, 7:11] = post[:, 1:, action]
                solo = margin[i, source, truth]
                average = (margin[i, 0, left] + margin[i, 1, right]) / 2
                signed[:, 11:13] = 8 * _vote(
                    np.array([solo if changed else average, solo])
                )
                signed[:, 13] = whole[:, i, left, right, action]
                signed[:, 14] = whole[:, i, a, b, 0]
                credit[:, cause] += (8 + (1 - 2 * t) * signed) * weight
    # Two equally likely worlds, two half-points, and two units of selection
    # probability. One intact, two corrupt and six foreign histories per world.
    unit = 32 * 2 * 8 * 2 * 2
    by_cause = credit / (unit * np.array([1, 2, 6])[:, None])
    return {"expected": by_cause.mean(axis=1), "byCause": by_cause}


def rebuild(d, raw):
    pick, margin = _features(d)
    actions, full = _choices(raw)
    return {"actions": actions, "full": full, "pick": pick}, _scores(
        d, actions, full, pick, margin
    )


def verify(d, raw, z, y):
    policy, result = rebuild(d, raw)
    _check({k: z[k] for k in policy}, policy)
    _check({k: y[k] for k in result}, result)
    return result


def report():
    import rtm_repair_memoprobe_data as src

    io, pins = src.io, src.PINS
    d = io.load(src.DEST, pins[7611])
    raw = [io.load(src.file(n, m), pins[n]) for n, m in enumerate(src.MODELS, 7612)]
    z = io.load(src.file(7614, "policy"), pins[7614])
    y = io.load(src.file(7615, "score"), pins[7615])
    return {
        "run": 7616,
        "registration": src.REG,
        "sources": [pins[n] for n in range(7611, 7616)],
        "layout": "Rebuild two-display decisions and the repeat selection. Compare actual outputs and enumerate all intact, corrupt and foreign histories for fifteen methods.",
    }, verify(d, raw, z, y)


if __name__ == "__main__":
    import rtm_repair_memoprobe_data as src

    src.io.save(src.file(7616, "verify"), *report())

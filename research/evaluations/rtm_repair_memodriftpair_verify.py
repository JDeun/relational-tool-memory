"""R8109. Replay independent service changes and paired decision comparisons."""

import numpy as np


def _check(actual, expected, name):
    if actual.shape != expected.shape or actual.dtype.kind != expected.dtype.kind:
        raise ValueError(f"Unexpected {name} dimensions or dtype")
    if actual.dtype.kind == "f":
        if actual.dtype != np.float64 or not np.isfinite(actual).all():
            raise ValueError(f"Expected finite double precision {name}")
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, err_msg=name)
    else:
        np.testing.assert_array_equal(actual, expected, err_msg=name)


def _public(keys):
    """Recover the candidate amounts per card without the query-to-card labels."""
    if keys.shape != (768, 8) or keys.dtype.kind not in "biu":
        raise ValueError("Expected 256 northern rows and 512 southern observations")
    x = keys[256:].astype(np.int64).reshape(32, 4, 2, 2, 8)
    if not np.isin(x, (0, 1)).all() or not x[..., 1:3].all():
        raise ValueError("Expected ambiguous binary observations")
    np.testing.assert_array_equal(x[:, :, :, 0], x[:, :, :, 1])
    first = x[:, :, 0, 0]
    np.testing.assert_array_equal(x[:, :, 1, 0], first[..., [0, 1, 2, 3, 6, 7, 4, 5]])
    fixed = first[..., [0, 1, 2, 3, 4, 6]]
    np.testing.assert_array_equal(fixed, np.repeat(fixed[:, :1], 4, axis=1))
    flipped = first[..., 4::2] ^ first[..., 5::2]
    np.testing.assert_array_equal(
        2 * flipped[..., 0] + flipped[..., 1], np.tile(np.arange(4), (32, 1))
    )
    return 6 + (first[..., :1] ^ flipped)


def _actions(y, candidates):
    """Reconstruct all choices before consulting the matched service labels."""
    neural, binding = y["neural"], y["binding"]
    for scores, shape in ((neural, (2, 32, 4, 2, 8)), (binding, (2, 32, 4, 10))):
        if (
            scores.shape != shape
            or scores.dtype != np.float64
            or not np.isfinite(scores).all()
        ):
            raise ValueError("Expected finite signed scores for every state")
    amount = np.empty((2, 32, 4, 2, 19), dtype=np.int64)
    amount[..., :8] = 6 + (neural > 0)
    # The forced-opposite control alone excludes equal answers.
    slot = neural[..., 4]
    amount[..., 0, 8] = 6 + (slot[..., 0] > slot[..., 1])
    amount[..., 1, 8] = 13 - amount[..., 0, 8]
    for query in (0, 1):
        amount[..., query, 9:] = np.where(
            binding >= 0,
            candidates[None, ..., query, None],
            candidates[None, ..., 1 - query, None],
        )
    return amount


def _target(d, candidates):
    match = d["match"]
    if (
        match.shape != (512,)
        or match.dtype.kind not in "biu"
        or not np.isin(match, (0, 1)).all()
    ):
        raise ValueError("Expected a service assignment for each southern row")
    index = match.reshape(32, 4, 2, 2).astype(np.int64)
    # The first query may correspond to either displayed card. Each reversal
    # changes the displayed index while preserving the underlying assignment.
    base = index[:, 0, 0, 0]
    pattern = np.array([[0, 1], [1, 0]])
    expected = base[:, None, None, None] ^ pattern
    np.testing.assert_array_equal(index, np.broadcast_to(expected, index.shape))
    target = np.take_along_axis(candidates, index[:, :, 0], axis=2)
    other = np.take_along_axis(candidates[:, :, ::-1], index[:, :, 1], axis=2)
    np.testing.assert_array_equal(other, target)
    _check(d["target"], target, "target")
    if "allowed" in d:
        preferred = d["keys"][256::16, 3].astype(int)
        limits = np.where(
            np.arange(2) == preferred[:, None, None, None], target[..., None], 8
        )
        _check(d["allowed"], np.arange(1, 9) <= limits[..., None], "allowed")
    return target


def _lead(count):
    off = np.maximum(count[..., 1], count[..., 5])
    external = np.maximum(count[..., 2], count[..., 6])
    direct = count[..., 9:].max(-1)
    return count[..., :1] - np.stack((off, external, direct), axis=-1)


def _grade(amount, target, restored):
    if restored.shape != (2,) or restored.dtype.kind != "b":
        raise ValueError("Expected one restoration flag for each model")
    correct = amount == target[None, ..., None]
    wins = correct.all((2, 3))
    counts = wins.sum(1, dtype=np.int64)
    equal = target[..., 0] == target[..., 1]
    accuracy = np.stack([correct[:, mask].mean((1, 2)) for mask in (equal, ~equal)], 1)
    indices = np.random.default_rng(810402).integers(32, size=(4096, 32))
    frequency = np.zeros((4096, 32), dtype=np.int64)
    np.add.at(frequency, (np.arange(4096)[:, None], indices), 1)
    # Recompute the best control within each family on every resample.
    draws = _lead(frequency @ wins.astype(np.int64))
    interval = np.percentile(draws, [2.5, 97.5], axis=1).transpose(1, 2, 0) / 32
    lead = _lead(counts)
    slot = counts[:, 0]
    improved = (
        (slot >= 24)
        & (slot >= counts[:, 4] + 4)
        & (accuracy[:, :, 0] >= 0.85).all(1)
        & restored
    )
    internal = (
        improved
        & (lead >= 2).all(1)
        & (interval[..., 0] > 0).all(1)
        & (slot > counts[:, 3])
        & (slot > counts[:, 7])
    )
    return {
        "wins": wins,
        "counts": counts,
        "accuracy": accuracy,
        "delta": lead / 32,
        "interval": interval,
        "improved": improved,
        "internal": internal,
    }


def verify(d, y, z):
    candidates = _public(d["keys"])
    amount = _actions(y, candidates)
    _check(y["amount"], amount, "amount")
    target = _target(d, candidates)
    result = _grade(amount, target, y["restored"])
    for name, expected in result.items():
        _check(z[name], expected, name)
    return result


def report(*, save=False):
    import rtm_repair_memodriftpair_data as p

    result = verify(
        p.io.load(p.DEST, p.PINS[8104]),
        p.io.load(p.file(8107, "policy"), p.PINS[8107]),
        p.io.load(p.file(8108, "score"), p.PINS[8108]),
    )
    meta = {
        "run": 8109,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (8104, 8107, 8108)],
        "layout": "Verify all four independent service changes, matched requests and 19 decisions. Count complete providers, condition accuracy on equal or unequal quantities and reselect all three control families per paired draw.",
    }
    if save:
        p.io.save(p.file(8109, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)

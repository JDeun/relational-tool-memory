"""R7480. Reconstruct alias decisions, seven response paths and style sign tests."""

from itertools import product

import numpy as np
import rtm_repair_memobind_data as src
from rtm_repair_apimemo_relation import compare
from rtm_repair_apimemo_verify import _check

io, PINS = src.io, src.PINS
DEST = src.file(7480, "verify")
_EPS = 1e-12
_ROWS = (32, 2, 2, 2, 2, 2)


def _gap(x):
    """Canonical contrast of the original and reversed A/B displays."""
    return (x[..., 0, 0] - x[..., 0, 1]) - (x[..., 1, 0] - x[..., 1, 1])


def _vote(gap):
    return np.where(abs(gap) <= _EPS, 0, np.sign(gap)).astype(np.int8)


def _field(r, key, shape):
    x = np.asarray(r[key])
    if x.shape != shape or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError(f"Invalid {key} logits")
    return x.astype(np.float64, copy=False)


def _gates(r):
    requested = _gap(_field(r, "name", (32, 2, 2, 2, 2))) < -_EPS
    function = _gap(_field(r, "function", (32, 2, 2, 2, 2))) < -_EPS
    role = _gap(_field(r, "role", (32, 2, 2, 2, 2, 2, 2)))
    result = np.empty((32, 2, 2, 2, 5), dtype=bool)
    for i, lang, m, k in np.ndindex(32, 2, 2, 2):
        name = requested[i, lang, k]
        first, flipped = role[i, lang, m, k]
        result[i, lang, m, k] = (
            name == function[i, lang, m],
            first > _EPS,
            first + flipped > _EPS,
            name == m,
            m == k,
        )
    return result


def _fixed(runs):
    if np.shape(runs) != (32, 3, 3):
        raise ValueError("Expected 32 three-call episodes")
    margin = np.empty((32, 2))
    for i, (past, probe, query) in enumerate(runs):
        for world in (0, 1):
            margin[i, world] = compare(
                past[0], past[world + 1], probe[0], probe[world + 1], *query
            )[2]
    return _vote(margin)


def decisions(d, raw):
    """Route all worlds and literal values with the same two estimated names."""
    if len(raw) != 2:
        raise ValueError("Expected both models")
    fixed = _fixed(d["runs"])
    gates = np.stack([_gates(r) for r in raw])
    votes = np.empty((2, *_ROWS, 7), dtype=np.int8)
    for model, r in enumerate(raw):
        x = _field(r, "logits", (10, 2, 1024, 2))
        choice = _vote(_gap(x.reshape(10, 2, *_ROWS, 2)))
        for i, lang, m, k, slip, world in np.ndindex(_ROWS):
            paths = choice[:, world, i, lang, m, k, slip]
            off, old, joint, external, distance = paths[:5]
            selected = votes[model, i, lang, m, k, slip, world]
            if gates[model, i, lang, m, k, 0]:
                selected[:] = (
                    joint,
                    off,
                    joint,
                    old,
                    fixed[i, world],
                    distance,
                    external,
                )
            else:
                selected[:] = (off, off, joint, off, off, off, off)
    return {"gates": gates, "votes": votes}


def _adjusted(diff):
    """Pair the two domains by style, then enumerate 256 by 256 sign assignments."""
    grouped = diff[:, :16] + diff[:, 16:]
    values = grouped.transpose(1, 0, 2).reshape(16, 12)
    signs = np.array(list(product((-1, 1), repeat=8)), dtype=np.int64)
    a, b = signs @ values[:8], signs @ values[8:]
    magnitude = abs(a[:, None, :] + b[None, :, :])
    counts = (magnitude >= abs(values.sum(0))).sum((0, 1))
    # Each tied count receives the correction of its first rank.
    adjusted = np.empty(12)
    for i, count in enumerate(counts):
        upper = max(t * (counts >= t).sum() for t in counts if t <= count)
        adjusted[i] = min(1.0, upper / 2**16)
    return adjusted.reshape(2, 6)


def rebuild(z):
    """Evaluate both assignments together and score each source against its key."""
    g = np.asarray(z["gates"])
    v = np.asarray(z["votes"])[..., :7]
    if (
        g.shape != (2, 32, 2, 2, 2, 5)
        or g.dtype.kind != "b"
        or v.shape != (2, *_ROWS, 7)
        or v.dtype.kind != "i"
        or not np.isin(v, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid binding decisions")
    mapped, asked, slip, world = np.indices((2, 2, 2, 2))
    use = mapped == asked
    right = g == use[:, :, 0, 0, None]
    by_language = right.mean((1, 4)).transpose(0, 2, 1, 3)
    both = (right[:, :, :, 0] & right[:, :, :, 1]).mean((1, 2, 3))

    target = 1 - 2 * np.where(use, world, slip)
    credit = np.where(v == 0, 1, 2 * (v == target[..., None]))
    totals = credit.sum((2, 3, 4, 5, 6))
    return {
        "byLanguage": by_language,
        "both": both,
        "accuracy": totals.sum(1) / 2048,
        "adjusted": _adjusted(totals[..., :1] - totals[..., 1:]),
    }


def report():
    d = io.load(src.DEST, PINS[7475])
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7476)]
    z = decisions(d, raw)
    y = rebuild(z)
    for n, label, result in ((7478, "policy", z), (7479, "score", y)):
        stored = io.load(src.file(n, label), PINS[n])
        subset = {k: stored[k] for k in result}
        key = "votes" if n == 7478 else "accuracy"
        if subset[key].shape[-1] != 16:
            raise ValueError("Expected sixteen registered response methods")
        subset[key] = subset[key][..., :7]
        _check(subset, result)
    return {
        "run": 7480,
        "registration": src.REG,
        "sources": [PINS[i] for i in range(7475, 7480)],
        "layout": "Rebuild five source decisions, seven primary response paths, paired source accuracy, and twelve Holm-adjusted two-sided tests over sixteen styles.",
    }, y


if __name__ == "__main__":
    io.save(DEST, *report())

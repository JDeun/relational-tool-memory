"""R7508. Recover the four source decisions and replay all frozen response paths."""

import numpy as np
import rtm_repair_memobranch_data as src
from rtm_repair_apimemo_verify import _check
from rtm_repair_memobranch_recount import recount

io, PINS = src.io, src.PINS
DEST = src.file(7508, "verify")
_EPS = 1e-12
_GRID = (32, 2, 2, 2, 2)


def _headers(d):
    """Match complete public statements in either order, without using the mapping ID."""
    names, headers = np.asarray(d["aliases"]), np.asarray(d["headers"])
    if names.shape != (32, 2) or headers.shape != (32, 2, 2, 2):
        raise ValueError("Unexpected source declaration layout")
    result = np.empty((32, 2, 2), dtype=bool)
    for i, lang in np.ndindex(32, 2):
        aliases = names[i]
        if aliases[0] == aliases[1] or any(not a or '"' in a for a in aliases):
            raise ValueError("Ambiguous aliases")
        valid = {}
        roles = (("function", "printed slip"), ("함수", "전표"))[lang]
        for spelling in ('"{a}" = {r}', '{r} ["{a}"]', '"{a}" ({r})', '{r} → "{a}"'):
            for owner in (0, 1):
                pair = frozenset(
                    spelling.format(a=aliases[owner ^ j], r=role)
                    for j, role in enumerate(roles)
                )
                valid[pair] = owner
        for mapping, lines in enumerate(headers[i, lang]):
            key = frozenset(lines)
            if key not in valid:
                raise ValueError("Expected one function and one printed slip")
            result[i, lang, mapping] = valid[key]
    return result


def _vote(margin):
    return np.where(abs(margin) <= _EPS, 0, np.sign(margin)).astype(np.int8)


def _gap(raw, key, shape):
    x = np.asarray(raw[key])
    if x.shape != shape or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError(f"Invalid {key} capture")
    a, b = np.moveaxis(x.astype(np.float64), -1, 0)
    diff = a - b
    if key == "logits":
        return diff[..., ::2] - diff[..., 1::2]
    return diff[..., 0] - diff[..., 1]


def _gates(raw, owner):
    asked = _gap(raw, "name", (32, 2, 2, 2, 2)) < -_EPS
    called = _gap(raw, "function", (32, 2, 2, 2, 2)) < -_EPS
    color = _gap(raw, "color", (32, 2, 2, 2, 2, 2))
    result = np.empty((32, 2, 2, 2, 4), dtype=bool)
    for i, lang, mapping, request in np.ndindex(32, 2, 2, 2):
        chosen = asked[i, lang, request]
        actual = owner[i, lang, mapping]
        first, swapped = color[i, lang, request]
        # On either color tie, neither alias has signed support.
        sign = -1 if actual else 1
        result[i, lang, mapping, request] = (
            sign * (first - swapped) > _EPS,
            chosen == called[i, lang, mapping],
            chosen == actual,
            sign * first > _EPS,
        )
    return result


def _cosine(vectors):
    x = np.asarray(vectors, dtype=np.float64)
    if (
        x.ndim != 4
        or x.shape[:3] != (32, 3, 2)
        or not x.shape[3]
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid execution features")
    result = np.empty((32, 2))
    for i, world in np.ndindex(32, 2):
        q = x[i, 2, 0] - x[i, 2, 1]
        result[i, world] = (x[i, 0, world] @ q + x[i, 1, world] @ q) / 2
    return _vote(result)


def decisions(d, raw):
    if len(raw) != 2:
        raise ValueError("Expected two frozen models")
    owner = _headers(d)
    gates = np.stack([_gates(r, owner) for r in raw])
    new, old = _cosine(d["testPhi"]), _cosine(d["oldPhi"])
    paths = np.empty((2, *_GRID, 2, 16), dtype=np.int8)
    for model, r in enumerate(raw):
        gaps = _gap(r, "logits", (13, 2, 1024, 2))
        for row, keys in enumerate(np.ndindex(*_GRID)):
            i = keys[0]
            gap = gaps[:, :, row]
            delta = _vote(gap - gap[0])
            paths[model][keys] = np.column_stack(
                (
                    delta[1],
                    _vote(gap[0]),
                    delta[2],
                    delta[3],
                    _vote(gap[4]),
                    new[i],
                    old[i],
                    new[i],
                    delta[1],
                    _vote(gap[1]),
                    *delta[5:11],
                )
            )

    active = gates[..., 0, None, None]
    votes = np.where(active[..., None], paths, paths[..., 1:2])
    slip = np.array([1, -1], dtype=np.int8)[:, None]
    votes[..., 7] = np.where(active, paths[..., 7], slip)
    votes[..., 8] = np.where(gates[..., 1, None, None], paths[..., 8], paths[..., 1])
    return {"paths": paths, "votes": votes, "gates": gates}


def report():
    d = io.load(src.DEST, PINS[7503])
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7504)]
    z = decisions(d, raw)
    y = recount(z)
    for n, label, expected in ((7506, "policy", z), (7507, "score", y)):
        saved = io.load(src.file(n, label), PINS[n])
        _check({key: saved[key] for key in expected}, expected)
    return {
        "run": 7508,
        "registration": src.REG,
        "sources": [PINS[n] for n in range(7503, 7508)],
        "layout": "Reparse the public declarations, reconstruct four source gates and sixteen answer paths, then independently recount paired source and answer checks.",
    }, y


if __name__ == "__main__":
    io.save(DEST, *report())

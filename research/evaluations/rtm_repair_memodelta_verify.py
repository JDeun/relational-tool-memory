"""R7487. Independently replay off-subtracted paths and paired style tests."""

import numpy as np
import rtm_repair_memobind_data as src
from rtm_repair_apimemo_verify import _check

io, PINS = src.io, src.PINS
_GRID = (32, 2, 2, 2, 2, 2)


def _vote(x):
    return np.where(np.abs(x) <= 1e-12, 0, np.sign(x)).astype(np.int8)


def decisions(old, raw):
    """Apply the frozen name gate after computing all ungated contrasts."""
    gates = np.asarray(old["gates"])
    fixed = np.asarray(old["fixed"], dtype=float)
    if (
        len(raw) != 2
        or gates.shape != (2, 32, 2, 2, 2, 5)
        or gates.dtype.kind != "b"
        or fixed.shape != (32, 2)
        or not np.isfinite(fixed).all()
    ):
        raise ValueError("Invalid R7478 controls or missing backbone")
    paths = np.empty((2, *_GRID, 9), dtype=np.int8)
    votes = np.empty_like(paths)
    for model, r in enumerate(raw):
        x = np.asarray(r["logits"])
        if (
            x.shape != (10, 2, 1024, 2)
            or x.dtype.kind != "f"
            or not np.isfinite(x).all()
        ):
            raise ValueError("Invalid two-display reader logits")
        if not np.array_equal(x[0, 0], x[0, 1]):
            raise ValueError("World-dependent off path")
        x = x.astype(np.float64, copy=False)
        first = x[:, :, ::2, 0] - x[:, :, ::2, 1]
        reverse = x[:, :, 1::2, 0] - x[:, :, 1::2, 1]
        paired = first - reverse
        for row, idx in enumerate(np.ndindex(_GRID[:-1])):
            item, lang, mapping, request, _ = idx
            use = gates[model, item, lang, mapping, request, 0]
            gap = paired[:, :, row]
            off = gap[0]
            margins = np.stack(
                [
                    gap[2] - off,
                    gap[2],
                    gap[4],
                    gap[3] - off,
                    fixed[item],
                    gap[7] - off,
                    gap[8] - off,
                    gap[9] - off,
                    gap[3],
                ],
                axis=1,
            )
            key = (model, *idx)
            paths[key] = _vote(margins)
            votes[key] = paths[key] if use else _vote(off)[:, None]
    return {"votes": votes, "paths": paths}


def _adjusted(diff):
    """Flip each shared style once, jointly for the two corresponding domains."""
    if diff.shape != (2, 32, 4) or diff.dtype.kind != "i":
        raise ValueError("Expected four paired integer contrasts per backbone")
    # Each bit codes one shared signed contribution, including zero differences.
    signs = 2 * ((np.arange(65536)[:, None] >> np.arange(16)) & 1) - 1
    counts = np.empty((2, 4), dtype=np.int64)
    for m, k in np.ndindex(2, 4):
        d = diff[m, :, k].astype(np.int64)
        totals = signs @ (d[:16] + d[16:])
        counts[m, k] = np.count_nonzero(np.abs(totals) >= abs(d.sum()))
    ranks = np.argsort(counts.ravel())
    scaled = counts.ravel()[ranks] * np.arange(8, 0, -1)
    result = np.empty(8)
    result[ranks] = np.minimum(1, np.maximum.accumulate(scaled) / 65536)
    return result.reshape(2, 4)


def rebuild(z):
    """Separate the deployed choices from always-on function diagnostics."""
    votes, paths = np.asarray(z["votes"]), np.asarray(z["paths"])
    for x in (votes, paths):
        if (
            x.shape != (2, *_GRID, 9)
            or x.dtype.kind != "i"
            or not np.isin(x, [-1, 0, 1]).all()
        ):
            raise ValueError("Unexpected nine-path vote grid")
    totals = np.zeros((2, 32, 9), dtype=np.int64)
    function = np.zeros((2, 9), dtype=np.int64)
    agreement = np.zeros(2, dtype=np.int64)
    for mapping, request, slip, world in np.ndindex(2, 2, 2, 2):
        active = mapping == request
        target = 1 - 2 * (world if active else slip)
        key = (slice(None), slice(None), slice(None), mapping, request, slip, world)
        v = votes[key]
        totals += np.where(v == 0, 1, 2 * (v == target)).sum(2)
        if active:
            p = paths[key]
            function += np.where(p == 0, 1, 2 * (p == target)).sum((1, 2))
            agreement += (p[..., 0] == p[..., 2]).sum((1, 2))
    return {
        "accuracy": totals.sum(1) / 2048,
        "functionOnly": function / 1024,
        "agreement": agreement / 512,
        "adjusted": _adjusted(totals[..., :1] - totals[..., 1:5]),
    }


def report():
    import rtm_repair_memodelta_policy as p

    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7476)]
    z = decisions(io.load(src.file(7478, "policy"), PINS[7478]), raw)
    y = rebuild(z)
    for n, label, expected in ((7485, "policy", z), (7486, "score", y)):
        saved = io.load(p.file(n, label), PINS[n])
        _check({k: saved[k] for k in expected}, expected)
    return {
        "run": 7487,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7476, 7477, 7478, 7485, 7486)],
        "layout": "Reconstruct nine conditional and always-on votes. Verify function-only agreement, accuracy and eight Holm-adjusted two-sided tests over sixteen shared styles.",
    }, y


if __name__ == "__main__":
    import rtm_repair_memodelta_policy as p

    io.save(p.file(7487, "verify"), *report())

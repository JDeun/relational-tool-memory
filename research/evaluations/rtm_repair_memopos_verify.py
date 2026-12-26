"""R7493. Reconstruct position-sensitive paths and both paired test families."""

import numpy as np
from rtm_repair_apimemo_verify import _check

_SHAPE = (32, 2, 2, 2, 2, 2)


def _vote(margin):
    return np.where(abs(margin) <= 1e-12, 0, np.sign(margin)).astype(np.int8)


def _cosine(phi):
    x = np.asarray(phi, dtype=np.float64)
    if (
        x.ndim != 4
        or x.shape[:3] != (32, 3, 2)
        or x.shape[-1] == 0
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected two records and one query with two options per item")
    margin = np.empty((32, 2))
    for i, world in np.ndindex(32, 2):
        diff = x[i, 2, 0] - x[i, 2, 1]
        a = x[i, 0, world] @ diff
        b = x[i, 1, world] @ diff
        margin[i, world] = (a + b) / 2
    return _vote(margin)


def _physical(r, old_ties, new_ties):
    x = r["logits"]
    scaled = np.asarray(r["scaledLogits"])
    native = np.asarray(r["native"])
    errors = [np.asarray(r[k]) for k in ("trainError", "replayError")]
    if (
        scaled.shape != (2, 1024, 2)
        or native.shape != (1024, 2)
        or not np.array_equal(x[0, 0], x[0, 1])
        or not all(np.isfinite(v).all() for v in (scaled, native, *errors))
        or any(not e.size or (e < 0).any() for e in errors)
    ):
        raise ValueError("Invalid baseline, replay diagnostics or scaled control")
    stats = np.array(
        [
            *(e.max() for e in errors),
            abs(x[0, 0] - native).max(),
            abs(x[7] - x[1]).max(),
        ]
    )
    if (stats > [0.003, 0.003, 0.003, 1e-5]).any():
        raise ValueError("Replay or restoration drift above limit")
    for mask, alternatives in ((old_ties, (x[2], scaled)), (new_ties, (x[1], x[3]))):
        rows = np.repeat(mask, 32)
        for values in alternatives:
            if not np.array_equal(values[:, rows], x[0][:, rows]):
                raise ValueError("Equal candidate vectors caused a write")
    return stats


def decisions(d, raw):
    """Read both worlds with the same source choice for either slip value."""
    gate = np.asarray(d["gate"])
    if len(raw) != 2 or gate.shape != (2, 32, 2, 2, 2) or gate.dtype.kind != "b":
        raise ValueError("Invalid gate or backbone count")
    old, new = _cosine(d["oldPhi"]), _cosine(d["testPhi"])
    paths = np.empty((2, *_SHAPE, 7), dtype=np.int8)
    scaled = np.empty((2, *_SHAPE), dtype=np.int8)
    ties = [(v[:, 2, 0] == v[:, 2, 1]).all(-1) for v in (d["oldPhi"], d["testPhi"])]
    stats = []
    for m, r in enumerate(raw):
        logits = np.asarray(r["logits"])
        if (
            logits.shape != (13, 2, 1024, 2)
            or logits.dtype.kind != "f"
            or not np.isfinite(logits).all()
        ):
            raise ValueError("Unexpected capture shape, type or values")
        stats.append(_physical(r, *ties))
        x = logits.astype(np.float64, copy=False)
        contrast = x[..., 0] - x[..., 1]
        paired = contrast[..., ::2] - contrast[..., 1::2]
        if not np.array_equal(
            _vote(paired[7] - paired[0]), _vote(paired[1] - paired[0])
        ):
            raise ValueError("Restoration changed a paired choice")
        extra = r["scaledLogits"].astype(np.float64)
        delta = extra[..., 0] - extra[..., 1]
        scaled[m] = _vote(delta[:, ::2] - delta[:, 1::2] - paired[0]).T.reshape(_SHAPE)
        for row, keys in enumerate(np.ndindex(*_SHAPE[:-1])):
            off, joint, reduced, external, prewrite = paired[:5, :, row]
            paths[m][keys] = np.column_stack(
                (
                    _vote(joint - off),
                    _vote(off),
                    _vote(reduced - off),
                    old[keys[0]],
                    new[keys[0]],
                    _vote(prewrite),
                    _vote(external - off),
                )
            )
    votes = np.where(gate[..., None, None, None], paths, paths[..., 1:2])
    return {"paths": paths, "votes": votes, "stats": np.stack(stats), "scaled": scaled}


def _adjusted(contrasts):
    """Count every sign assignment, including equality in both tails."""
    d = np.asarray(contrasts, dtype=np.int64)
    if d.shape[-1] != 16:
        raise ValueError("Each paired contrast requires sixteen sign units")
    count = np.empty(d.shape[:-1], dtype=np.int64)
    for ix in np.ndindex(count.shape):
        sums = np.zeros(1, dtype=np.int64)
        for value in d[ix]:
            sums = np.concatenate((sums + value, sums - value))
        count[ix] = np.count_nonzero(abs(sums) >= abs(d[ix].sum()))
    # A common denominator allows the Holm ordering to use integer counts.
    adjusted = np.empty_like(count, dtype=float)
    for ix, value in np.ndenumerate(count):
        upper = max(t * np.count_nonzero(count >= t) for t in count.flat if t <= value)
        adjusted[ix] = min(upper / 2**16, 1.0)
    return adjusted


def _credit(choices, target):
    return np.where(choices == 0, 1, 2 * (choices == target))


def rebuild(z):
    """Use conditional votes for overall utility and unrestricted paths for F."""
    paths, votes = (np.asarray(z[k])[..., :7] for k in ("paths", "votes"))
    for x in (paths, votes):
        if (
            x.shape != (2, *_SHAPE, 7)
            or x.dtype.kind != "i"
            or not np.isin(x, (-1, 0, 1)).all()
        ):
            raise ValueError("Invalid seven-path decision table")
    extra = np.asarray(z["scaled"])
    if extra.shape != (2, *_SHAPE) or not np.isin(extra, (-1, 0, 1)).all():
        raise ValueError("Invalid scaled votes")
    overall = np.zeros((2, 32, 7), dtype=np.int64)
    function = np.zeros_like(overall)
    language = np.zeros((2, 2, z["votes"].shape[-1]), dtype=np.int64)
    scaled = np.zeros((2, 32), dtype=np.int64)
    for m, k, slip, world in np.ndindex(2, 2, 2, 2):
        target = 1 - 2 * (world if m == k else slip)
        index = (slice(None),) * 3 + (m, k, slip, world)
        overall += _credit(votes[index], target).sum(2)
        language += _credit(z["votes"][index], target).sum(1)
        if m == k:
            function += _credit(paths[index], target).sum(2)
            scaled += _credit(extra[index], target).sum(2)

    # Each style contributes one position item and its distinct reference item.
    per_style = overall[:, :16] + overall[:, 16:]
    gains = per_style[..., :1] - per_style[..., 1:]
    accuracy = overall.sum(1) / 2048
    adjusted = _adjusted(gains.transpose(0, 2, 1))
    good = (
        (accuracy[:, :1] - accuracy[:, 1:] >= 0.02)
        & (language[..., :1] > language[..., 1:7]).all(1)
        & (adjusted <= 0.05)
    )
    position = np.stack(
        (function[0, :, 4] - function[0, :, 3], *(function[..., 0] - function[..., 2]))
    )
    ph = _adjusted(position[:, :16])
    change = position.reshape(3, 2, 16).sum(2) / 512
    return {
        "scaled": scaled.reshape(2, 2, 16).sum(2) / 512,
        "accuracy": accuracy,
        "language": language / 1024,
        "adjusted": adjusted,
        "good": good,
        "unique": good.all(1),
        "byDomain": function.reshape(2, 2, 16, 7).sum(2) / 512,
        "positionHolm": ph,
        "positionChange": change,
        "positionValid": (change[:, 0] >= 0.05)
        & (change[:, 1] >= -0.02)
        & (ph <= 0.05),
    }


def report():
    import rtm_repair_memopos_data as src

    io, pins = src.io, src.PINS
    d = io.load(src.file(7488, "data"), pins[7488])
    raw = [
        io.load(src.file(n, name), pins[n])
        for n, name in ((7489, "qwen"), (7490, "gemma"))
    ]
    z = decisions(d, raw)
    y = rebuild(z)
    for n, label, expected in ((7491, "policy", z), (7492, "score", y)):
        saved = io.load(src.file(n, label), pins[n])
        if n == 7491:
            for field in ("paths", "votes"):
                np.testing.assert_array_equal(saved[field][..., 10], z[field][..., 0])
        subset = {k: saved[k] for k in expected}
        for key in ("paths", "votes", "accuracy", "byDomain", "language"):
            if key in subset:
                if subset[key].shape[-1] != 16:
                    raise ValueError("Expected all sixteen saved methods")
                subset[key] = subset[key][..., :7]
        _check(subset, expected)
    return {
        "run": 7493,
        "registration": src.REG,
        "sources": [pins[i] for i in range(7488, 7493)],
        "layout": "Verify replay, restored votes and scaled geometry control. Check the seven main paths, language and domain scores, both Holm families and their final decisions.",
    }, y


if __name__ == "__main__":
    import rtm_repair_memopos_data as src

    src.io.save(src.file(7493, "verify"), *report())

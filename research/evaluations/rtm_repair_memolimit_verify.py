"""R7499. Verify the observed ceiling for switching between two fixed choices."""

import numpy as np
from rtm_repair_apimemo_verify import _check

_ROWS = (32, 2, 2, 2, 2, 2)


def _sign(x):
    out = np.zeros(np.shape(x), dtype=np.int8)
    out[x > 1e-12] = 1
    out[x < -1e-12] = -1
    return out


def decisions(d, raw):
    """Recover each display before checking the sufficient sign condition."""
    gate = np.asarray(d["gate"])
    if len(raw) != 2 or gate.shape != (2, 32, 2, 2, 2) or gate.dtype.kind != "b":
        raise ValueError("Unexpected gate or backbone count")
    choice = np.empty((2, *_ROWS, 4), dtype=np.int8)
    certified = np.empty(choice.shape[:-1], dtype=bool)
    for model, r in enumerate(raw):
        x = np.asarray(r["logits"])
        if (
            x.shape != (13, 2, 1024, 2)
            or x.dtype.kind != "f"
            or not np.isfinite(x).all()
        ):
            raise ValueError("Invalid position capture")
        if not np.array_equal(x[0, 0], x[0, 1]):
            raise ValueError("World-dependent off choice")
        x = x.astype(np.float64, copy=False)
        first = x[:, :, ::2, 0] - x[:, :, ::2, 1]
        second = x[:, :, 1::2, 0] - x[:, :, 1::2, 1]
        p0, p1 = _sign(first[4]), _sign(second[4])
        d0, d1 = _sign(first[1] - first[0]), _sign(second[1] - second[0])
        same = (p0 * p1 == -1) & (p0 == d0) & (p1 == d1)
        certified[model] = same.T.reshape(_ROWS)
        off, full, pre = (first - second)[[0, 1, 4]]
        for k, gap in enumerate((pre, full - off, full, off)):
            choice[model, ..., k] = _sign(gap).T.reshape(_ROWS)
    if np.any(certified & (choice[..., 0] != choice[..., 1])):
        raise ValueError("Certified choices must coincide")
    return {"choice": choice, "gate": gate, "certified": certified}


def rebuild(z):
    """Recount the gate-on and known-function samples separately in half points."""
    accuracy = np.empty((2, 2, 3))
    distance = np.empty((2, 2))
    gain = np.empty((2, 2, 2))
    counts = np.zeros((2, 2), dtype=np.int64)
    for model in range(2):
        points = [[], []]
        for idx in np.ndindex(_ROWS):
            i, lang, mapping, request, slip, world = idx
            selected = z["gate"][model, i, lang, mapping, request]
            row = z["choice"][model][idx]
            cert = z["certified"][model][idx]
            target = 1 - 2 * (world if mapping == request else slip)
            for domain in range(2):
                if domain and mapping != request:
                    continue
                off = not domain and not selected
                answers = np.full(3, row[3]) if off else row[:3]
                points[domain].append(
                    np.where(answers == 0, 1, 2 * (answers == target))
                )
                counts[model, domain] += int(off or cert)
        for domain, rows in enumerate(points):
            credit = np.asarray(rows)
            n = 2 * len(rows)
            accuracy[model, domain] = credit.sum(0) / n
            pre, delta, full = credit.T
            # For either truth, absolute credit difference equals vote distance.
            distance[model, domain] = np.abs(pre - delta).sum() / n
            best = np.maximum(pre, delta)
            gain[model, domain, 0] = (best - pre).sum() / n
            gain[model, domain, 1] = (np.maximum(best, full) - pre).sum() / n
    return {
        "accuracy": accuracy,
        "distance": distance,
        "oracleGain": gain,
        "certified": counts,
        "ceiling": distance[:, 0] < 0.02,
    }


def verify(d, raw, z, s):
    """Check the recorded decisions and summary against the two raw captures."""
    derived = decisions(d, raw)
    _check({k: z[k] for k in derived}, derived)
    y = rebuild(derived)
    _check({k: s[k] for k in y}, y)
    return y


def report():
    import rtm_repair_memolimit_policy as p

    io, pins = p.io, p.PINS
    d = io.load(p.src.DEST, pins[7488])
    raw = [io.load(p.src.file(n, m), pins[n]) for n, m in enumerate(p.src.MODELS, 7489)]
    z = io.load(p.file(7497, "policy"), pins[7497])
    s = io.load(p.file(7498, "score"), pins[7498])
    return {
        "run": 7499,
        "registration": p.REG,
        "sources": [pins[n] for n in (7488, 7489, 7490, 7497, 7498)],
        "layout": "Verify sign certificates and paired choices from raw displays. Recount accuracy, choice distance and two- and three-way oracle gains for conditional and known-function decisions.",
    }, verify(d, raw, z, s)


if __name__ == "__main__":
    import rtm_repair_memolimit_policy as p

    p.io.save(p.file(7499, "verify"), *report())

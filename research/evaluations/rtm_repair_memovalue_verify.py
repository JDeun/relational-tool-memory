"""R7565. Independently price a repeat against five cross-selected alternatives."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofrozen_verify import _tail
from rtm_repair_memorepeat_verify import _RATES

_SHAPE = (2, 2, 2, 32, 8)
_MASS = 2 * len(_RATES) * 20**2
_POINTS = 4 * _MASS  # Two ways to break a selection tie and two half-points.


def _validate(z):
    for key in ("joint", "first", "last", "repeat", "past"):
        if np.shape(z[key]) != (*_SHAPE, 2, 2):
            raise ValueError(f"Invalid {key} dimensions")
    for key in ("joint", "first", "last"):
        if z[key].dtype.kind != "i" or not np.isin(z[key], (-1, 0, 1)).all():
            raise ValueError(f"Invalid {key} readout")
    if not np.isin(z["past"], (0, 0.5, 1)).all() or z["repeat"].dtype.kind != "b":
        raise ValueError("Invalid selection rule")
    agree = (z["first"] == z["last"]) & (z["first"] != 0)
    if not np.array_equal(~agree, z["repeat"]):
        raise ValueError("Repeat decisions must depend only on signed agreement")
    if "rates" in z and not np.array_equal(z["rates"], np.array(_RATES) / 20):
        raise ValueError("Unexpected error pairs")


def _points(z):
    """Count each world and observed history under the five equally likely regimes."""
    references = np.zeros((*_SHAPE, 5), dtype=np.int64)
    endpoints = np.zeros((*_SHAPE, 2), dtype=np.int64)
    repeats = np.zeros(_SHAPE, dtype=np.int64)
    for w, a, b in np.ndindex(2, 2, 2):
        mass = sum(
            (p if w != a else 20 - p) * (q if w != b else 20 - q) for p, q in _RATES
        )
        joint = 1 + (1 - 2 * w) * z["joint"].astype(np.int64)
        together = joint[..., a, b]
        first = 1 + (1 - 2 * w) * z["first"][..., a, b].astype(np.int64)
        last = 1 + (1 - 2 * w) * z["last"][..., a, b].astype(np.int64)
        left = (2 * z["past"][..., a, b]).astype(np.int64)
        right = 2 - left
        active = z["repeat"][..., a, b]
        repeats += mass * active
        references += mass * np.stack(
            (
                2 * together,
                2 * first,
                2 * last,
                left * first + right * last,
                left * last + right * first,
            ),
            axis=-1,
        )
        # Only the selected slot can change. The old answer survives a
        # skipped repeat at both extremes of response reliability.
        for error, reply in enumerate((w, 1 - w)):
            replacement = left * joint[..., reply, b] + right * joint[..., a, reply]
            endpoints[..., error] += mass * np.where(active, replacement, 2 * together)
    return references, endpoints, repeats


def _test(diff):
    language = diff.reshape(2, 2, 2, 32, 2, 4).sum((3, 5))
    paired = (diff[..., :16, :] + diff[..., 16:, :]).sum(-1)
    p = np.array([_tail(v) for v in paired.reshape(8, 16)])
    rank = p.argsort()
    corrected = np.empty_like(p)
    corrected[rank] = np.minimum(
        1.0, np.maximum.accumulate(p[rank] * np.arange(8, 0, -1))
    )
    adjusted = corrected.reshape(2, 2, 2)
    # The main test uses nine correct replies per ten independent repeats.
    passed = (
        (100 * paired.sum(-1) >= 10 * _POINTS * 32 * 8)
        & (language > 0).all(-1)
        & (adjusted <= 0.05)
    )
    return adjusted, passed


def rebuild(z):
    _validate(z)
    references, endpoints, repeats = _points(z)
    total = references.sum(axis=(3, 4))
    target = np.empty(_SHAPE, dtype=np.int64)
    chosen = np.empty((2, 2, 2), dtype=np.int64)
    for panel, model, method in np.ndindex(2, 2, 2):
        training = total[1 - panel, model, method].tolist()
        # list.index resolves ties in registration order, with no test scores.
        j = training.index(max(training))
        chosen[panel, model, method] = j
        target[panel, model, method] = references[panel, model, method, :, :, j]
    clean, wrong = np.moveaxis(endpoints, -1, 0)
    noisy = 9 * clean + wrong
    adjusted, passed = _test(noisy - 10 * target)
    # Copying the old response always recovers the unmodified joint output.
    selective = np.stack(
        (20 * clean, 2 * noisy, noisy + 10 * references[..., 0]), axis=-1
    )
    den = _POINTS * 32 * 8
    slope = (wrong - clean).sum((-2, -1))
    gap = (target - clean).sum((-2, -1))
    root = np.divide(gap, slope, out=np.zeros_like(gap, dtype=float), where=slope != 0)
    return {
        "baseline": total / den,
        "chosen": chosen,
        "target": target.sum((-2, -1)) / den,
        "selective": selective.sum((3, 4)) / (20 * den),
        "usage": repeats.sum((-2, -1)) / (_MASS * 32 * 8),
        "adjusted": adjusted,
        "passed": passed,
        "slope": slope / den,
        "root": root,
    }


def verify(z, y):
    result = rebuild(z)
    _check({key: y[key] for key in result}, result)
    return result


def report():
    import rtm_repair_memovalue_policy as p
    import rtm_repair_memovalue_score as s

    z = p.io.load(p.DEST, p.PINS[7563])
    y = p.io.load(s.DEST, p.PINS[7564])
    return {
        "run": 7565,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (7563, 7564)],
        "layout": "Cross-select a no-repeat reference by integer totals, then compare the two endpoint responses, reliability mixtures and eight paired tests.",
    }, verify(z, y)


if __name__ == "__main__":
    import rtm_repair_memovalue_policy as p

    p.io.save(p.file(7565, "verify"), *report())

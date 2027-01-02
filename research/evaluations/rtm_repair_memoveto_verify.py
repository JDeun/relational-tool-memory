"""R7580. Rebuild conflict vetoes and audit effects from the original choices."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memoaudit_verify import _RATES, _UNIT, _held_out, _points, _tail


def decisions(x):
    v = np.asarray(x["paths"])
    if (
        v.shape != (2, 32, 8, 2, 2, 3, 8)
        or v.dtype.kind != "i"
        or not np.isin(v, (-1, 0, 1)).all()
        or not np.array_equal(x["rates"], np.asarray(_RATES) / 20)
        or (v[..., 4] != v[..., 0, 0, None]).any()
    ):
        raise ValueError("Invalid original audit")
    hidden = v[..., 0, 0]
    out = np.empty_like(v)
    for signal, reverse in enumerate((0, 2, 1)):
        row = out[..., signal, :]
        shown = v[..., signal, 0]
        conflict = (v[..., 1, 5] * v[..., 2, 5] == -1) & (signal != 0)
        row[..., 0] = np.where(conflict, v[..., signal, 5], hidden)
        row[..., 1] = shown
        row[..., 2] = v[..., signal, 5]
        row[..., 3] = np.where(conflict, shown, hidden)
        row[..., 4] = hidden
        for target, source, default in ((5, 7, 3), (6, 6, 6)):
            # Each control tests its own single-record predictions.
            disagree = (signal != 0) & (v[..., 1, source] * v[..., 2, source] == -1)
            row[..., target] = np.where(
                disagree, v[..., signal, source], v[..., 0, default]
            )
        row[..., 7] = np.where(conflict, v[..., reverse, 5], hidden)
    return {
        "paths": out,
        "opposite": v[..., 0][..., [0, 2, 1]],
        "rates": np.asarray(x["rates"]),
        "groups": np.asarray(x["groups"]),
    }


def _paired(points):
    stable = points[:, 0]
    diff = stable[..., :1] - stable[..., 1:]
    lang = np.stack([diff[:, :, i : i + 4].sum((1, 2)) for i in (0, 4)], axis=1)
    style = (diff[:, :16] + diff[:, 16:]).sum(2)
    p = np.empty((2, 7))
    for m, control in np.ndindex(p.shape):
        p[m, control] = _tail(style[m, :, control])
    order = np.argsort(p.ravel())
    adjusted = np.empty(p.size)
    adjusted[order] = np.minimum(
        1, np.maximum.accumulate(p.ravel()[order] * np.arange(p.size, 0, -1))
    )
    adjusted = adjusted.reshape(p.shape)
    # One half percentage point divides the exact denominator. Use a single
    # integer tick for the strictly positive margin against a reversed sign.
    half = _UNIT * 256 // 200
    limits = np.array([half] * 4 + [4 * half] * 2 + [1], dtype=np.int64)
    reverse = (points[:, 1, ..., 0] - points[:, 1, ..., 4]).sum((1, 2))
    passed = (
        (adjusted <= 0.05)
        & (lang > 0).all(1)
        & (lang.sum(1) >= limits)
        & (reverse >= -half)[:, None]
    )
    return adjusted, passed


def recount(z):
    total, single, unit = _points(z["paths"])
    expected = _held_out(total, z["groups"], _UNIT)
    conflict = _held_out(single, z["groups"], unit)
    adjusted, passed = _paired(total)
    # Evaluate sign reversal with the same world, flags and test errors.
    swapped = z["paths"].copy()
    swapped[..., 1] = z["opposite"]
    opposite = _points(swapped)[0][..., 1].sum((2, 3))
    shown = total[..., 1].sum((2, 3))
    hidden = total[..., 4].sum((2, 3))
    # Swapping the audit sign equals reversing the test reliabilities here
    # because every environment has its mirror with the same weight.
    np.testing.assert_array_equal(opposite, shown[:, ::-1])
    return {
        "expected": expected,
        "conflict": conflict,
        "adjusted": adjusted,
        "passed": passed,
        "exposure": (shown + opposite - 2 * hidden) / (2 * 256 * _UNIT),
        "direction": (shown - opposite) / (2 * 256 * _UNIT),
    }


def verify(x, z, y):
    rebuilt = decisions(x)
    _check({k: z[k] for k in rebuilt}, rebuilt)
    measured = recount(rebuilt)
    _check({k: y[k] for k in measured}, measured)
    return measured


def report():
    import rtm_repair_memoaudit_policy as prior
    import rtm_repair_memoveto_policy as p
    import rtm_repair_memoveto_score as s

    x = p.io.load(prior.DEST, p.PINS[7572])
    z = p.io.load(p.DEST, p.PINS[7578])
    y = p.io.load(s.DEST, p.PINS[7579])
    return {
        "run": 7580,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (7572, 7578, 7579)],
        "layout": "Recreate seven controls and conflict decisions from R7572. Recount stable and reversed audits, exposure and direction, eight folds and fourteen paired style comparisons.",
    }, verify(x, z, y)


if __name__ == "__main__":
    import rtm_repair_memoveto_policy as p

    p.io.save(p.file(7580, "verify"), *report())

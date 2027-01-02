"""R7586. Check signed edits, reliability transfer, and direction-free effects."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memoaudit_verify import _RATES, _UNIT, _held_out, _paired, _points
from rtm_repair_memofeedback_verify import _contrast, _cosine, _vote

_DEN = _UNIT * 256
_GROUPS = np.arange(32).reshape(4, 8).T


def decisions(d, raw):
    if len(raw) != 2 or not np.array_equal(d["styles"], np.arange(32) % 16):
        raise ValueError("Changed model or style blocks")
    cos = _cosine(d["testPhi"])
    paths = np.empty((2, 32, 8, 2, 2, 3, 8), np.int8)
    # Enumerate in the saved display order and retain the function requests.
    rows = [
        j
        for j, (_, _, role, asked, _) in enumerate(np.ndindex(32, 2, 2, 2, 2))
        if role == asked
    ]
    for m, r in enumerate(raw):
        base = _contrast(r, "off", (1024, 2))
        ab = _contrast(r, "logits", (7, 3, 7, 2, 1024, 2))
        gap = ab[..., ::2] - ab[..., 1::2]
        shift = gap - (base[::2] - base[1::2])
        # The learned direct score is already a choice contrast.
        shift[:, :, 3] = gap[:, :, 3]
        signed = _vote(shift)
        for a, b in np.ndindex(2, 2):
            # Use the world of the second observation. Reconstruct the same
            # observations from the complementary world as a leakage check.
            state = 0 if a == b else 1
            opposite = 5 if a == b else 4
            v = signed[state, :, :, b]
            np.testing.assert_array_equal(v, signed[opposite, :, :, 1 - b])
            if state == 0:
                np.testing.assert_array_equal(v, signed[3, :, :, b])
            dst = paths[m, :, :, a, b]
            dst[..., :7] = v[..., rows].transpose(2, 0, 1).reshape(32, 8, 3, 7)
            dst[..., 7] = np.column_stack(
                (cos[:, b, state], cos[:, a, 6], cos[:, b, 2])
            )[:, None, :]
    return paths


def _tests(total):
    stable, reversed_ = total[:, 0], total[:, 1]
    adjusted, _ = _paired(stable)
    delta = stable[..., :1] - stable[..., 1:]
    lang = np.stack([delta[:, :, i : i + 4].sum((1, 2)) for i in (0, 4)], 1)
    threshold = (_DEN // 200) * np.array([4, 4, 4, 1, 1, 4, 4])
    loss = (reversed_[..., 4] - reversed_[..., 0]).sum((1, 2))
    passed = (
        (adjusted <= 0.05)
        & (lang > 0).all(1)
        & (lang.sum(1) >= threshold)
        & (loss[:, None] <= _DEN // 200)
    )
    return adjusted, passed


def _effects(total):
    # Integer numerators preserve strict comparisons at equal exposure.
    sums = total.sum((2, 3))
    stable, reversed_ = sums[:, 0, [0, 5]], sums[:, 1, [0, 5]]
    hidden = sums[:, 0, 4]
    np.testing.assert_array_equal(hidden, sums[:, 1, 4])
    exposure = stable + reversed_ - 2 * hidden[:, None]
    direction = stable - reversed_
    reduced = (
        (abs(exposure[:, 0]) <= 2 * _DEN // 400)
        & (abs(exposure[:, 0]) < abs(exposure[:, 1]))
        & (direction[:, 0] > 0)
    )
    return exposure / (2 * _DEN), direction / (2 * _DEN), reduced


def recount(paths):
    if (
        paths.shape != (2, 32, 8, 2, 2, 3, 8)
        or paths.dtype.kind != "i"
        or not np.isin(paths, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid signed paths")
    if (paths[..., 4] != paths[..., 0, 4, None]).any():
        raise ValueError("Hidden control changed with the sign")
    total, single, unit = _points(paths)
    adjusted, passed = _tests(total)
    exposure, direction, reduced = _effects(total)
    return {
        "expected": _held_out(total, _GROUPS, _UNIT),
        "conflict": _held_out(single, _GROUPS, unit),
        "adjusted": adjusted,
        "passed": passed,
        "exposure": exposure,
        "direction": direction,
        "reduced": reduced,
    }


def verify(d, raw, z, y):
    paths = decisions(d, raw)
    _check({"paths": z["paths"]}, {"paths": paths})
    for key, reference in (("groups", _GROUPS), ("rates", np.asarray(_RATES) / 20)):
        if key in z:
            np.testing.assert_array_equal(z[key], reference)
    result = recount(paths)
    _check({k: y[k] for k in result}, result)
    return result


def report():
    import rtm_repair_memosigned_data as src

    io, pins = src.io, src.PINS
    d = io.load(src.DEST, pins[7581])
    raw = [io.load(src.file(n, m), pins[n]) for n, m in enumerate(src.MODELS, 7582)]
    z = io.load(src.file(7584, "policy"), pins[7584])
    y = io.load(src.file(7585, "score"), pins[7585])
    return {
        "run": 7586,
        "registration": src.REG,
        "sources": [pins[n] for n in range(7581, 7586)],
        "layout": "Recreate votes from both display orders and equivalent hidden worlds. Verify held-out audits, fourteen style comparisons, reversal protection and signed effects against the unmarked baseline.",
    }, verify(d, raw, z, y)


if __name__ == "__main__":
    import rtm_repair_memosigned_data as src

    src.io.save(src.file(7586, "verify"), *report())

"""R6888. Independent projection, finite differences and threshold replay for Gemma."""

from math import fsum, sqrt

import numpy as np

AMPLITUDES = (0.0005, 0.01, 0.2)
TIE = 1e-12
TOL = 1e-9


def arr(data, key, shape):
    a = np.asarray(data[key])
    if a.shape != shape or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError(f"Invalid {key}")
    return a.astype(float, copy=False)


def choose(x):
    return (x > TIE).astype(int) - (x < -TIE).astype(int)


def check_equal(key, actual, expected, *, choices=False, limit=TOL):
    discrepancy = abs(actual - expected)
    if not np.isfinite(discrepancy).all() or discrepancy.max() > limit:
        raise ValueError(f"Mismatch in {key}")
    if choices and not np.array_equal(choose(actual), choose(expected)):
        raise ValueError(f"Choice changed in {key}")
    return discrepancy


def crossed(panel):
    """Contract the final role and placement dimensions."""
    return np.einsum("...ij,i,j->...", panel, [0.5, -0.5], [0.5, -0.5])


def replay(raw, run):
    coef = arr(raw, "coef", (1536,))
    gradient = arr(raw, "gradient", (96, 2, 2, 1536))
    scale = arr(raw, "scale", ()).item()
    length = sqrt(fsum(coef * coef))
    if not (length > 0 and scale > 0):
        raise ValueError("Invalid write or training scale")
    # Sum each directional derivative independently of the policy evaluator.
    unit = coef / length
    expected = np.outer(AMPLITUDES, unit)
    direction_error = check_equal(
        "directions",
        arr(run, "directions", (3, 2, 1536)),
        np.stack((expected, -expected), axis=1).astype(np.float32),
    )
    derivative = np.array([fsum(unit * g) for g in gradient.reshape(-1, 1536)]).reshape(
        96, 2, 2
    )
    factor = length / scale
    projected = crossed(derivative) * factor
    shift = fsum(projected[:48]) / 48
    offset_error = check_equal("offset", arr(raw, "offset", ()), shift)
    clean = arr(raw, "base", (96, 2, 2, 2))
    signed = arr(run, "signed", (96, 2, 2, 3, 2, 2))
    old = arr(raw, "signed", (48, 2, 2, 2, 2, 2))[:, :, :, 0]
    logit_error = check_equal("20% logits", signed[48:, :, :, 2], old, limit=0.002)

    # Checkerboard weights jointly reverse sign and answer, not role or placement.
    kernel = np.array([[0.5, -0.5], [-0.5, 0.5]])
    slope = np.einsum("tijaso,so->atij", signed, kernel)
    slope /= np.array(AMPLITUDES)[:, None, None, None]
    live = crossed(slope) * factor
    center = np.array([[shift, fsum(row[:48]) / 48, 0] for row in live])
    score = live[:, None, 48:] - center[:, :, None]
    original = crossed(np.einsum("tijso,so->tij", old, kernel)) * factor / 0.2 - shift
    if not np.array_equal(choose(original), choose(score[2, 0])):
        raise ValueError("Original 20% decision changed")
    ordinary = arr(run, "ordinaryError", (6,))
    if (
        (ordinary < 0).any()
        or ordinary.max() > 0.002
        or not np.array_equal(
            arr(run, "ordinaryFirst", (6,)), arr(run, "ordinaryLast", (6,))
        )
    ):
        raise ValueError("Bypass drift")
    return {
        "slope": slope,
        "derivative": derivative,
        "score": score,
        "center": center,
        "tangent": projected[48:] - shift,
        "off": crossed(clean[48:, ..., 0] - clean[48:, ..., 1]),
    }, {
        "directionError": direction_error.max(),
        "offsetError": offset_error,
        "logitError": logit_error.max(),
        "ordinaryError": ordinary.max(),
    }


def verify(raw, run, policy, grade):
    rebuilt, out = replay(raw, run)
    for key, a in rebuilt.items():
        error = check_equal(
            key,
            a,
            arr(policy, key, a.shape),
            choices=key in ("score", "tangent", "off"),
        )
        out[key + "Error"] = error.max(-1) if key == "score" else error.max()
    pairs = np.asarray(grade["pairs"])
    if (
        pairs.shape != (6, 2, 2, 2)
        or pairs.dtype.kind not in "iu"
        or not np.array_equal(np.sort(pairs.ravel()), np.arange(48))
    ):
        raise ValueError("Invalid development pairs")
    # Pair order is positive then negative. Invert the shuffled index.
    labels = 1 - 2 * (pairs.ravel().argsort() % 2)
    decisions = choose(rebuilt["score"])
    hits = (1 + decisions * labels) / 2
    rate = hits.sum(-1) / 48
    check_equal("hit", hits, arr(grade, "hit", hits.shape), limit=0)
    check_equal("rate", rate, arr(grade, "rate", rate.shape))
    out.update(
        choice=decisions.astype(np.int8),
        score=rebuilt["score"],
        rate=rate,
        checked=np.asarray(decisions.size),
        passed=np.asarray(True),
    )
    return out


def report():
    import rtm_repair_binding_data as old
    import rtm_repair_strength_run as src

    numbers = (6881, 6885, 6886, 6887)
    raw = src.io.load(old.file(6881, "gemma"), src.PINS[6881])
    run, policy, grade = [
        src.io.load(src.file(n, name), src.PINS[n])
        for n, name in zip(numbers[1:], ("run", "policy", "score"), strict=True)
    ]
    return {
        "run": 6888,
        "registration": src.REG,
        "sources": [src.PINS[n] for n in numbers],
        "amplitudes": AMPLITUDES,
        "layout": "Scores and choices by amplitude, threshold (gradient training mean, live training mean, zero) and development request. Absolute maxima for reconstruction errors. Check 20% replay and ordinary outputs separately at 0.002.",
    }, verify(raw, run, policy, grade)


if __name__ == "__main__":
    import rtm_repair_strength_run as src

    src.io.save(src.file(6888, "check"), *report())

"""R7544. Independently reconstruct single-record agreement and repeat utility."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofrozen_verify import _tail
from rtm_repair_memorepeat_verify import _RATES, _signed

# Two truths, two error rates in twentieths, two tie branches, twenty
# replacement units and two half-points of credit per final answer.
_MASS = 2 * 20 * 20
_DEN = _MASS * 2 * 20 * 2


def decisions(x):
    margin = np.asarray(x["margin"], dtype=float)
    paths = np.asarray(x["paths"])
    if (
        margin.shape != (2, 32, 2, 2, 2, 2, 2, 7, 9)
        or not np.isfinite(margin).all()
        or not np.array_equal(paths, _signed(margin))
    ):
        raise ValueError("Invalid frozen readouts")
    shape = (2, 7, 32, 8, 2, 2)
    joint = np.empty(shape, dtype=np.int8)
    single = np.empty_like(joint)
    repeat = np.empty(shape, dtype=bool)
    past = np.empty(shape)
    for j, (lang, alias, slip) in enumerate(np.ndindex(2, 2, 2)):
        # These are precisely the two mappings requesting an actual function.
        row = margin[:, :, lang, alias, alias, slip, :, :, :7]
        for a, b in np.ndindex(2, 2):
            tied = a == b
            first = row[:, :, a, 6]
            recent = row[:, :, b, 2]
            both = _signed(row[:, :, a, 0 if tied else 4])
            alt = _signed(row[:, :, 1 - a, 5 if tied else 1])
            if not np.array_equal(both, alt):
                raise ValueError("Identical observations disagree across truths")
            old, check = _signed(first), _signed(recent)
            joint[..., j, a, b] = both.swapaxes(1, 2)
            single[..., j, a, b] = check.swapaxes(1, 2)
            repeat[..., j, a, b] = ((old == 0) | (old != check)).swapaxes(1, 2)
            diff = abs(first) - abs(recent)
            past[..., j, a, b] = (0.5 + 0.5 * _signed(diff)).swapaxes(1, 2)
    return {"joint": joint, "single": single, "repeat": repeat, "past": past}


def _paired(common):
    # Sum the five environments before grouping the paired styles.
    delta = common[:, :1] - common[:, 1:]
    language = delta.reshape(2, 6, 32, 2, 4).sum((2, 4))
    styles = (delta[:, :, :16] + delta[:, :, 16:]).sum(-1)
    p = np.array([_tail(row) for row in styles.reshape(12, 16)])
    order = p.argsort()
    adjusted = np.empty(12)
    adjusted[order] = np.minimum(
        1.0, np.maximum.accumulate(p[order] * np.arange(12, 0, -1))
    )
    adjusted = adjusted.reshape(2, 6)
    passed = (
        (100 * styles.sum(-1) >= 2 * 5 * 32 * 8 * _DEN)
        & (language > 0).all(-1)
        & (adjusted <= 0.05)
    )
    return adjusted, passed


def rebuild(z):
    joint = z["joint"].astype(np.int64)
    single = z["single"].astype(np.int64)
    choice = (2 * z["past"]).astype(np.int64)
    # The random skip control is mixed later within each language.
    mass = np.zeros((2, 7, 5, 32, 8), dtype=np.int64)
    points = np.zeros((*mass.shape, 3, 5), dtype=np.int64)
    for w, error_past, error_check in np.ndindex(2, 2, 2):
        a, b = w ^ error_past, w ^ error_check
        weights = np.array(
            [
                (p if error_past else 20 - p) * (q if error_check else 20 - q)
                for p, q in _RATES
            ]
        )
        active = z["repeat"][..., a, b]
        pick = choice[..., a, b]
        mass += np.einsum("i,rmlj->rmilj", weights, active)
        before = joint[..., a, b]
        for branch, reliability in enumerate(((20, 18, 9), (0, 2, 1), (0, 0, 10))):
            # A copy outcome keeps whichever original value was selected.
            left = joint[..., a if branch == 2 else w ^ branch, b]
            right = joint[..., a, b if branch == 2 else w ^ branch]
            always = pick * left + (2 - pick) * right
            cosine = pick[:, 6:] * left + (2 - pick[:, 6:]) * right
            outcomes = np.stack(
                (
                    np.where(active, always, 2 * before),
                    always,
                    2 * before,
                    2 * single[..., a, b],
                    np.where(active[:, 6:], cosine, 2 * before),
                ),
                axis=-1,
            )
            credit = 2 + (1 - 2 * w) * outcomes
            points += np.einsum("i,t,rmljc->rmiljtc", weights, reliability, credit)
    counts = mass.reshape(2, 7, 5, 32, 2, 4).sum((3, 5)) / (_MASS * 128)
    language = points.reshape(2, 7, 5, 32, 2, 4, 3, 5).sum((3, 5)) / (_DEN * 128)
    # Retention probability is the actual call rate, independent of the
    # observed choice but conditional on the method, language and rates.
    random = language[..., 2] + counts[..., None] * (
        language[..., 1] - language[..., 2]
    )
    expected = np.empty((2, 7, 3, 5, 6))
    expected[..., [0, 1, 3, 4, 5]] = language.mean(axis=3).swapaxes(2, 3)
    expected[..., 2] = random.mean(axis=3).swapaxes(2, 3)
    average = expected.mean(axis=3)
    versus_always = average[..., 0] - average[..., 1]
    valid = (
        (counts.mean(axis=(2, 3)) <= 0.8 + 1e-12)
        & (versus_always[..., 0] >= -0.005 - 1e-12)
        & (versus_always[..., 1:] >= -1e-12).all(-1)
        & (average[..., 0] >= average[..., 2] - 1e-12).all(-1)
    )
    adjusted, passed = _paired(points[..., 1, 4].sum(axis=2))
    return {
        "expected": expected,
        "counts": counts,
        "valid": valid,
        "adjusted": adjusted,
        "passed": passed,
    }


def verify(x, z, y):
    fresh = decisions(x)
    _check({key: z[key] for key in fresh}, fresh)
    result = rebuild(fresh)
    _check({key: y[key] for key in result}, result)
    return result


def report():
    import rtm_repair_memofeedback_data as src
    import rtm_repair_memoskip_policy as p

    io, pins = p.io, p.PINS
    x = io.load(src.file(7539, "policy"), pins[7539])
    z = io.load(p.DEST, pins[7542])
    y = io.load(p.file(7543, "score"), pins[7543])
    return {
        "run": 7544,
        "registration": p.REG,
        "sources": [pins[n] for n in (7539, 7542, 7543)],
        "layout": "Reconstruct decisions from the two visible reports. Integrate rerun outcomes, language-matched random omission and paired style tests with a common cosine policy.",
    }, verify(x, z, y)


if __name__ == "__main__":
    import rtm_repair_memoskip_policy as p

    p.io.save(p.file(7544, "verify"), *report())

"""R7532. Reconstruct the one-call audit and integrate all outcomes as integers."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofrozen_verify import _tail

_RATES = ((1, 7), (2, 5), (4, 4), (5, 2), (7, 1))
_EPS = 1e-12


def _signed(values):
    return np.where(abs(values) <= _EPS, 0, np.sign(values)).astype(np.int8)


def decisions(d, x):
    phi = np.asarray(d["testPhi"], dtype=np.float64)
    margin = np.asarray(x["margin"], dtype=np.float64)
    paths = np.asarray(x["paths"])
    if (
        phi.ndim != 4
        or phi.shape[:3] != (32, 3, 2)
        or not phi.shape[-1]
        or not np.isfinite(phi).all()
        or margin.shape != (2, 32, 2, 2, 2, 2, 2, 16)
        or not np.isfinite(margin).all()
        or not np.array_equal(_signed(margin), paths)
    ):
        raise ValueError("Invalid feature coordinates or signed readout")
    votes = np.empty((3, 32, 8, 2, 2, 3), dtype=np.int8)
    pick = np.empty((3, 32, 8, 2, 2, 6), dtype=float)
    for i, a, b in np.ndindex(32, 2, 2):
        query = phi[i, 2, 0] - phi[i, 2, 1]
        past = phi[i, 0, a] @ query
        probe = phi[i, 1, b] @ query
        votes[2, i, :, a, b] = _signed(np.array([(past + probe) / 2, past, probe]))
        for j, (l, m, s) in enumerate(np.ndindex(2, 2, 2)):
            row = margin[:, i, l, m, m, s]
            # Interpret the same observations under the two possible truths.
            # In one world the check is wrong, in the other the past is wrong.
            joint = row[:, a, 0 if a == b else 13]
            alternate = row[:, 1 - a, 14 if a == b else 10]
            if not np.array_equal(_signed(joint), _signed(alternate)):
                raise ValueError("Joint vote depends on unobserved truth")
            first, second = row[:, a, 15], row[:, b, 11]
            votes[:2, i, j, a, b] = _signed(np.column_stack((joint, first, second)))
            diff = np.array([*(abs(first) - abs(second)), abs(past) - abs(probe)])
            large = (1.0 + _signed(diff)) / 2
            choices = pick[:, i, j, a, b]
            choices[:, 0] = large
            choices[:, 1:4] = [0.5, 1, 0]
            choices[:, 4] = 1 - large
            choices[:, 5] = large[2]
    return {"votes": votes, "pick": pick}


def _test(perfect, denominator):
    delta = perfect[:2] - perfect[2]
    by_language = delta.reshape(2, 32, 2, 4).sum(axis=(1, 3))
    by_style = (delta[:, :16] + delta[:, 16:]).sum(axis=2)
    p = np.array([_tail(row) for row in by_style])
    adjusted = np.minimum(1.0, np.maximum(2 * p.min(), p))
    gains = by_style.sum(1)
    passed = (
        (100 * gains >= 2 * denominator) & (by_language > 0).all(1) & (adjusted <= 0.05)
    )
    return adjusted, passed


def rebuild(z):
    # Integer units: 2 worlds, observations in twentieths, 2 possible choices
    # on a tie, rerun mixture in twentieths, and 2 half-points per answer.
    votes = z["votes"][..., 0].astype(np.int64)
    twice = (2 * z["pick"]).astype(np.int64)
    totals = np.zeros((3, 3, 5, 7), dtype=np.int64)
    perfect = np.zeros((3, 32, 8), dtype=np.int64)
    for w, error_a, error_b in np.ndindex(2, 2, 2):
        a, b = w ^ error_a, w ^ error_b
        choice = twice[..., a, b, :]
        mass = np.array(
            [(p if error_a else 20 - p) * (q if error_b else 20 - q) for p, q in _RATES]
        )
        for outcome in (0, 1, 2):
            # Only the chosen observation is replaced. A copy retains the
            # original value, including any original error.
            left = votes[..., a if outcome == 2 else w ^ outcome, b]
            right = votes[..., a, b if outcome == 2 else w ^ outcome]
            sign = 1 - 2 * w
            score = np.empty((3, 32, 8, 7), dtype=np.int64)
            score[..., :6] = 2 + sign * (
                choice * left[..., None] + (2 - choice) * right[..., None]
            )
            score[..., 6] = 2 * (1 + sign * votes[..., a, b])
            if outcome == 0:
                perfect += mass.sum() * score[..., 0]
            weight = np.array(((20, 18, 9), (0, 2, 1), (0, 0, 10))[outcome])
            totals += np.einsum("rm,e,t->rtem", score.sum(axis=(1, 2)), mass, weight)
    base = 2 * 20**2 * 2 * 2 * 32 * 8
    expected = totals / (base * 20)
    adjusted, passed = _test(perfect, base * 5)
    average = totals.sum(axis=2)
    gain = average[..., :1] - average
    valid = (
        (100 * gain[:, 0, 1] >= base * 20 * 5)
        & (gain[:, 0, [2, 3, 5]] > 0).all(axis=1)
        & (gain[:, 1:, 1] >= 0).all(axis=1)
    )
    return {
        "expected": expected,
        "valid": valid,
        "adjusted": adjusted,
        "passed": passed,
    }


def verify(d, x, z, y):
    fresh = decisions(d, x)
    _check({key: z[key] for key in fresh}, fresh)
    result = rebuild(fresh)
    _check({key: y[key] for key in result}, result)
    return result


def report():
    import rtm_repair_memofrozen_data as src
    import rtm_repair_memorepeat_policy as p

    io, pins = p.io, p.PINS
    d = io.load(src.DEST, pins[7521])
    x = io.load(src.file(7524, "policy"), pins[7524])
    z = io.load(p.DEST, pins[7530])
    y = io.load(p.file(7531, "score"), pins[7531])
    return {
        "run": 7532,
        "registration": p.REG,
        "sources": [pins[n] for n in (7521, 7524, 7530, 7531)],
        "layout": "Recreate signed choices and integrate discrete rerun errors with integer masses. Compare the two readers with cosine by paired bilingual style.",
    }, verify(d, x, z, y)


if __name__ == "__main__":
    import rtm_repair_memorepeat_policy as p

    p.io.save(p.file(7532, "verify"), *report())

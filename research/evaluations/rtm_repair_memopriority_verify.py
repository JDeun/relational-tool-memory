"""R7559. Enumerate repeat responses and test selective priority on paired styles."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memocenter_policy import METHODS
from rtm_repair_memofrozen_verify import _tail
from rtm_repair_memorepeat_verify import _RATES


def _validate(z):
    rows = (2, 8, 32, 8)
    for key, shape in (
        ("joint", (*rows, 2, 2)),
        ("alone", (*rows, 2, 2)),
        ("weighted", (*rows, 2, 2, 2)),
    ):
        arr = np.asarray(z[key])
        if (
            arr.shape != shape
            or arr.dtype.kind != "i"
            or not np.isin(arr, (-1, 0, 1)).all()
        ):
            raise ValueError(f"Unexpected {key} decisions")
    past = np.asarray(z["past"])
    if (
        past.shape != (2, 32, 8, 2, 2)
        or not np.isin(past, (0, 0.5, 1)).all()
        or not np.array_equal(past[0], past[1])
    ):
        raise ValueError("Invalid choice probability")
    if not np.array_equal(z["rates"], np.array(_RATES) / 20):
        raise ValueError("Changed observation reliabilities")
    if not np.array_equal(z["readers"], METHODS[:8]):
        raise ValueError("Unexpected reader order")


def _choices(z, a, b, slot, result):
    """A repeat changes only its designated input. Slots retain their identities."""
    prior = (a, b)
    i, j = (result, b) if slot == 0 else (a, result)
    equal = z["joint"][..., i, j]
    favored = z["weighted"][..., slot, i, j]
    same = result == prior[slot]
    return np.stack(
        (
            favored if same else equal,
            equal,
            favored,
            equal if same else favored,
            z["alone"][..., 1 - slot, prior[1 - slot]],
            z["joint"][..., a, b],
            z["alone"][..., slot, result],
        ),
        axis=-1,
    )


def _integrate(z):
    rates = np.asarray(z["rates"], dtype=np.float64)
    expected = np.zeros((2, 8, 3, 5, 7))
    # Preserve integer observation masses for the signed permutation tests.
    noisy = np.zeros((2, 8, 32, 8, 7), dtype=np.int64)
    for truth, a, b, slot, result in np.ndindex(2, 2, 2, 2, 2):
        obs = np.where(np.array([a, b]) == truth, 1 - rates, rates)
        mass = 0.5 * obs.prod(axis=1)
        choose = z["past"][..., a, b]
        if slot:
            choose = 1 - choose
        independent = 0.9 if result == truth else 0.1
        repeat = np.array(
            [
                float(result == truth),
                independent,
                0.5 * independent + 0.5 * (result == (a, b)[slot]),
            ]
        )
        votes = _choices(z, a, b, slot, result)
        credit = np.where(votes == 0, 0.5, votes == 1 - 2 * truth)
        contribution = choose[:, None, :, :, None] * credit
        expected += np.einsum("rlp,t,e->rltep", contribution.mean((2, 3)), repeat, mass)
        # 2 truths x 20 x 20 observation weights x 10 response outcomes.
        # The two additional factors of 2 are slot and answer ties.
        weight = round(mass.sum() * independent * 8000)
        noisy += weight * (4 * contribution).astype(np.int64)
    return expected, noisy


def _contrasts(points):
    main = points[:, 0, ..., 0]
    references = [points[:, 0, ..., j] for j in (1, 2, 3, 6)]
    references.extend(points[:, j, ..., 0] for j in range(1, 8))
    return main[:, None] - np.stack(references, axis=1)


def _tests(noisy, means):
    difference = _contrasts(noisy)
    langs = difference.reshape(2, 11, 32, 2, 4).sum((2, 4))
    styles = (difference[:, :, :16] + difference[:, :, 16:]).sum(-1)
    p = np.array([_tail(row) for row in styles.reshape(-1, 16)]).reshape(2, 11)
    adjusted = np.empty_like(p)
    high = 0.0
    for prob in np.unique(p):
        high = max(high, prob * np.count_nonzero(p >= prob))
        adjusted[p == prob] = min(1.0, high)
    margins = np.array([1] * 4 + [2] * 7)
    passed = (
        (adjusted <= 0.05)
        & (langs > 0).all(-1)
        & (100 * styles.sum(-1) >= margins * 5 * 32000 * 32 * 8)
    )
    # Only the four policy comparisons have an additional loss constraint.
    extra = _contrasts(means)[:, :4]
    passed[:, :4] &= (extra[..., [0, 2]] >= -0.005 - 1e-12).all(-1)
    return p, adjusted, passed


def rebuild(z):
    _validate(z)
    expected, noisy = _integrate(z)
    means = expected.mean(axis=3)
    signed = z["weighted"]
    movement = (signed[..., 0, :, :] != signed[..., 1, :, :]).mean(axis=(2, 3, 4, 5))
    p, adjusted, passed = _tests(noisy, means)
    return {
        "expected": expected,
        "means": means,
        "movement": movement,
        "p": p,
        "adjusted": adjusted,
        "passed": passed,
    }


def verify(z, y):
    result = rebuild(z)
    _check({key: y[key] for key in result}, result)
    return result


def report():
    import rtm_repair_memopriority_policy as p
    import rtm_repair_memopriority_score as s

    z = p.io.load(p.DEST, p.PINS[7557])
    y = p.io.load(s.DEST, p.PINS[7558])
    return {
        "run": 7559,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (7557, 7558)],
        "layout": "Enumerate the selected input and observed replacement under each truth. Independently check all seven policies and the 22 paired contrasts.",
    }, verify(z, y)


if __name__ == "__main__":
    import rtm_repair_memopriority_policy as p

    p.io.save(p.file(7559, "verify"), *report())

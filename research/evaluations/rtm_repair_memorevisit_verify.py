"""R7607. Integrate a single targeted verification over both possible outcomes."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memobranch_verify import _vote
from rtm_repair_memorenew_verify import _MASS, _joint


def _risk(joint):
    # Marginal probabilities of the two error flags given the audit history.
    prior = 3 * joint[:, 0] + joint[:, 1]
    errors = np.column_stack([prior[:, 1].sum(1), prior[:, :, 1].sum(1)])
    return errors / prior.sum((1, 2))[:, None]


def _pick(values, risk):
    out = np.empty((81, 32, 2, 2, 6), dtype=np.int8)
    p, q = risk.T[:, :, None]
    for a, b in np.ndindex(2, 2):
        # The choice is frozen before observing the recheck.
        left, right = abs(values[:, 0, a]), abs(values[:, 1, b])
        target = out[:, :, a, b]
        target[..., 0] = _vote(left * p - right * q) + 1
        target[..., 1] = _vote(p - q) + 1
        target[..., 2] = _vote(left - right) + 1
        target[..., 3:] = (1, 2, 0)
    return out


def _revised(values, risk, left, right, source):
    # Keep the opposite source at its previous reliability. Even a matching
    # verification gives the checked source reliability one.
    confidence = 1 - 2 * risk
    confidence[:, source] = 1
    first = confidence[:, 0, None] * values[:, 0, left]
    last = confidence[:, 1, None] * values[:, 1, right]
    action = np.full(first.shape, source + 1, dtype=np.int8)
    action[abs(first) > 2 * abs(last)] = 3
    action[abs(last) > 2 * abs(first)] = 4
    return action, _vote(first + last)


def _integrate(x, risk, pick, joint):
    # All four calibration items are excluded per fold. Each item remains
    # seven times with the same law, so the multiplicity cancels.
    votes = x["actions"].sum(2, dtype=np.int64).transpose(2, 3, 1, 4, 0, 5)
    gate = x["gate"][..., 0]
    items = np.arange(32)
    total = np.zeros((2, 2, 16), np.int64)
    single = np.zeros_like(total)
    found = np.zeros((2, 6), np.int64)
    for a, b, truth in np.ndindex(2, 2, 2):
        mass = joint[:, :, a ^ truth, b ^ truth]
        chance = pick[:, :, a, b]
        before = votes[a, b, items, gate[:, :, a, b]]
        if a != b:
            hits = chance if a != truth else 2 - chance
            found += mass.T @ hits.sum(1)
        # Evaluate each possible selected record, including no-change reruns.
        for source in range(2):
            left, right = (truth, b) if source == 0 else (a, truth)
            current, weighted = _revised(x["values"], risk, left, right, source)
            after = votes[left, right]
            read = after[items, current]
            old = after[items, gate[:, :, left, right]]
            score = np.empty((81, 32, 2, 16), dtype=np.int64)
            score[..., :6] = read[..., 0, None]
            score[..., 6] = after[:, 3 + source, :, 0]
            score[..., 7] = old[..., 0]
            score[..., 8:12] = read[..., 1:5]
            score[..., 12] = 8 * weighted[..., None]
            score[..., 13] = before[..., 0]
            score[..., 14] = read[..., 5]
            score[..., 15] = before[..., 5]
            # Combine half-point credit for each of eight contexts with a
            # half-probability for each tied recheck. Only the first six
            # methods change which input is checked.
            weights = chance if source == 0 else 2 - chance
            credit = 8 + (1 - 2 * truth) * score
            credit[..., :6] *= weights[:, :, None, :]
            credit[..., 6:] *= weights[:, :, None, :1]
            points = np.einsum("hs,hmk->msk", mass, credit.sum(1))
            total += points
            if a != b:
                single += points
    conflict_mass = _MASS // 100 * 33
    return {
        "expected": total / (2 * 2 * 2 * 8 * 32 * _MASS),
        "conflict": single / (2 * 2 * 2 * 8 * 32 * conflict_mass),
        "found": found / (2 * 2 * 32 * conflict_mass),
    }


def rebuild(x):
    actions, gate, values = x["actions"], x["gate"], x["values"]
    if (
        actions.shape != (2, 32, 8, 2, 2, 5, 6)
        or actions.dtype.kind != "i"
        or not np.isin(actions, (-1, 0, 1)).all()
        or gate.shape != (81, 32, 2, 2, 3)
        or gate.dtype.kind != "i"
        or gate.min() < 0
        or gate.max() > 4
        or values.shape != (32, 2, 2)
        or values.dtype.kind != "f"
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid choices, fit values or prior action grid")
    joint = _joint().reshape(81, 2, 2, 2)
    risk = _risk(joint)
    pick = _pick(values, risk)
    return pick, _integrate(x, risk, pick, joint)


def verify(x, z, y):
    pick, result = rebuild(x)
    _check({"pick": z["pick"]}, {"pick": pick})
    _check({k: y[k] for k in result}, result)
    return result


def report():
    import rtm_repair_memofit_policy as prior
    import rtm_repair_memorevisit_policy as p

    x = p.io.load(prior.DEST, p.PINS[7599])
    z = p.io.load(p.DEST, p.PINS[7605])
    y = p.io.load(p.file(7606, "score"), p.PINS[7606])
    return {
        "run": 7607,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (7599, 7605, 7606)],
        "layout": "Rebuild the choice of one recheck, both possible updates and sixteen readouts. Verify total accuracy, single-error accuracy and probability of finding the erroneous record.",
    }, verify(x, z, y)


if __name__ == "__main__":
    import rtm_repair_memorevisit_policy as p

    p.io.save(p.file(7607, "verify"), *report())

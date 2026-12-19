"""R1206. Decide whether to ask before reading the non-target response."""

import numpy as np
import rtm_age_filter as age

SCORES = ("uncertain", "contrast", "value", "cause", "active")
POLICIES = ("original", "spacing", *SCORES, "all")


def scores(joint):
    # State x response x outcome, normalized after seeing the routine inspection.
    assert (
        joint.shape == (4, 2, 2) and joint.min() >= 0 and abs(joint.sum() - 1) < 1e-10
    )
    states = joint.sum(2)
    probs = states.sum(0)
    assert min(probs) > 0
    c, f = states[1:3].sum(1)
    a = c + f
    contrast = a * abs(states[1, 1] / c - states[2, 1] / f) if min(c, f) > 0 else 0.0

    def gain(rows):
        diff = rows - rows.sum(-1, keepdims=True) * probs
        return float((diff**2 / probs).sum())

    return {
        "uncertain": contrast * 4 * (c / a) * (f / a) if a > 0 else 0.0,
        "contrast": contrast,
        "value": gain(joint[:, :, 1].sum(0)),
        "cause": gain(states),
        "active": gain(states[1:3].sum(0)),
    }


def choose(policy, j, remaining, schedule, t, price, values):
    if policy == "none":
        return False
    if policy == "all":
        return True
    if policy == "original":
        return t in schedule
    if policy == "spacing":
        return j % 4 == 1
    assert policy in values and policy in price and 0 <= remaining <= min(32 - j, 8)
    return bool(
        remaining
        and (remaining == 32 - j or values[policy] >= price[policy][j, remaining])
    )


def trace(
    first,
    prior,
    rows,
    error,
    h,
    schedule,
    read,
    policy,
    price,
    verify=True,
    *,
    extra=None,
    fixed_before=0,
):
    # Single schedule per path. Same age recursion as R1035, with both prospective replies.
    n, k = len(rows), len(first)
    assert n == 64 and h.shape == (2, n)
    before = first.copy()
    recovered = np.zeros(k)
    temp = np.zeros((n, k))
    change = np.zeros_like(temp)
    fault = np.zeros_like(temp)
    result = np.empty((n, 4, 2))
    ledger, values = {}, []
    for t, row in enumerate(rows):
        obs, base, same = age.decode(row, None, error)
        pred = temp @ obs
        evidence = pred.sum(-1)
        fault_weight = evidence @ fault
        changed = change.sum(1) @ pred

        def joint(
            base,
            same,
            old=before @ obs,
            new=changed,
            weight=fault_weight,
            restored=recovered @ obs,
        ):
            return np.stack((same * old, same * new, weight @ base, same * restored))

        current = joint(base, same)
        if row[3] is not None:
            options = [age.decode(row, r, error) for r in (0, 1)]
            table = np.stack([joint(b, s) for _, b, s in options], 1)
            assert np.max(abs(table.sum(1) - current)) < 1e-12
            score = scores(table / current.sum())
            if extra is not None:
                other = extra(
                    table,
                    options,
                    obs.sum(1),
                    before + recovered,
                    evidence @ change,
                    (change.sum(1) @ temp) * obs.sum(1),
                    fault_weight,
                )
                assert score.keys().isdisjoint(other)
                score.update(other)
            take = choose(
                "original" if t < fixed_before else policy,
                len(values),
                8 - len(ledger),
                schedule,
                t,
                price,
                score,
            )
            values.append(score)
            if take:
                answer = read(t)
                assert answer in (0, 1)
                answer = int(answer)
                ledger[t] = answer
                _, base, same = options[answer]
                current = table[:, answer]
        norm = current.sum()
        assert norm > 0
        result[t] = current / norm
        prob = obs.sum(1)
        before *= same * prob / norm
        recovered *= same * prob / norm
        change *= same * evidence[:, None] / norm
        fault *= evidence[:, None] * base.sum(1) / norm
        temp *= prob
        np.divide(temp, evidence[:, None], out=temp, where=evidence[:, None] > 0)
        recovered += ((change + fault) * h[1, :, None]).sum(0)
        for branch in (change, fault):
            branch[1:] = branch[:-1] * (1 - h[1, :-1, None])
            branch[0] = 0.5 * h[0, t] * before
        temp[1:] = temp[:-1].copy()
        temp[0] = prior
        before *= 1 - h[0, t]
        assert (
            abs(before.sum() + recovered.sum() + change.sum() + fault.sum() - 1) < 1e-10
        )
    assert len(ledger) == {"none": 0, "all": 32}.get(policy, 8) and len(values) == 32
    if verify:
        ref = age.filter_age(first, prior, rows, ledger, error, h[None])[0]
        np.testing.assert_allclose(result, ref, rtol=0, atol=1e-10)
    return ledger, result, values

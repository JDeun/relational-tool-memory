"""R5807. Bound the value of one preexisting diagnostic under provenance noise."""

from itertools import product
from math import factorial

import numpy as np
import rtm_failure_log_messages as logs
import rtm_regex_adaptive as task

REG = "7711e8bcf564e040741266a7e634b0cca0654e0e"
DEST = task.DEST.with_name("rtm-autoresearch-5807-failure-log-ceiling.json")


def population():
    def counts(k):
        return [(a, b, k - a - b) for a in range(k + 1) for b in range(k + 1 - a)]

    # Exchangeable within each segment. A possible shift is after 3 or 9.
    table = np.array(list(product(counts(3), counts(6), counts(3))))
    denom = np.array([factorial(i) for i in range(7)])[table].prod((1, 2))
    mult = factorial(3) ** 2 * factorial(6) // denom
    assert mult.sum() == 3**12
    h = np.stack(
        [np.concatenate([np.repeat(np.arange(3), x) for x in row]) for row in table]
    )
    evidence, base = task.law.infer(h, task.law.HELD)
    weight = mult * evidence
    np.testing.assert_allclose(weight @ base, 1 / 3, atol=1e-12, rtol=0)
    return h, mult, weight, base


def test_log(base, error):
    if not 0 <= error <= 1:
        raise ValueError("Invalid substitution probability")
    likelihood = np.where(task.PAIRS[:, 0, None] == np.arange(2), 1 - error, error)
    joint = base[:, :, None] * likelihood
    chance = joint.sum(1)
    conditional = joint.transpose(0, 2, 1) / chance[:, :, None]
    action = task.choose(conditional)
    costs = []
    for y in (0, 1):
        p = conditional[:, y]
        scores = task.law.prev.risk(p, p)
        costs.append(scores.min(1))
    return action, (chance * np.stack(costs, axis=-1)).sum(1)


def bounds():
    h, mult, mass, base = population()
    blind = task.law.prev.risk(base, base).min(-1)
    actions, info = test_log(base, 0.25)
    placebo, control = test_log(base, 0.5)
    np.testing.assert_array_equal(placebo[:, 0], placebo[:, 1])
    np.testing.assert_allclose(blind, control, rtol=0, atol=1e-12)
    changed = actions[:, 0] != actions[:, 1]
    return (
        {
            "blind": float(mass @ blind),
            "informed": float(mass @ info),
            "gain": float(mass @ (blind - info)),
            "policyFlips": float(mass @ changed),
            "nullGain": float(mass @ (blind - control)),
        },
        {
            "history": h,
            "multiplicity": mult,
            "mass": mass,
            "blind": blind,
            "informed": info,
            "null": control,
            "actions": actions,
        },
    )


def report():
    rows = logs.collect()
    observed, outputs = logs.validate(rows)
    first = np.array([logs.preliminary(x[0], x[5]) for x in rows]).reshape(8, 2, 2)
    metadata, arrays = bounds()
    passed = (
        metadata["gain"] >= 0.001
        and metadata["policyFlips"] >= 0.05
        and abs(metadata["nullGain"]) <= 1e-12
    )
    return (
        {
            "run": 5807,
            "registration": REG,
            "names": logs.NAMES,
            "markers": logs.MARKERS,
            "ordered": int(arrays["multiplicity"].sum()),
            "passed": passed,
            **metadata,
            "axes": "rows=[implementation,marker,mode,stage,exception,raw,normalized] audit only; messages=implementation,mode; outputs=implementation,probe/target,mode; actions=exchangeable class,log meaning",
        },
        {
            **arrays,
            "rows": np.array(rows, dtype=str),
            "messages": observed,
            "outputs": outputs,
            "preliminary": first,
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    task.save(DEST, *report())

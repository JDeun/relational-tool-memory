"""Descriptive follow-up on R8462. No rule is selected on these outcomes."""

import numpy as np
import rtm_repair_memodayalarm_data as data


def breakdown(choice, target, age, gate):
    """Count reader decisions, retaining all seeds on their common orders."""
    t = np.arange(len(age)) % data.TEST[2]
    active = gate > 1e-12
    result = {}
    for name, subset in (("switch", (age < 4) & (age < t)), ("steady", age >= 4)):
        for model, arms in zip(data.MODELS, choice, strict=True):
            soft, full, reset = np.moveaxis(arms[:, :, :3], -1, 0)
            possible = subset & (full != target) & (reset == target)
            cases = [
                possible & ~active,
                possible & active & (soft == full),
                possible & active & (soft != full) & (soft != target),
                possible & active & (soft == target),
            ]
            if not np.array_equal(np.stack(cases).sum(axis=0), possible):
                raise AssertionError("Unaccounted opportunity for correction")
            fixes = subset & (full != target) & (soft == target)
            damage = subset & (full == target) & (soft != target)
            total = subset.sum() * len(soft)
            result[name, model] = [
                int(m.sum()) for m in (possible, *cases, fixes, damage)
            ] + [int(total)]
    return result


def report():
    public, policy, score = map(data.read, (8458, 8461, 8462))
    rows = breakdown(policy["choice"], score["target"], score["age"], public["gate"])
    for j, model in enumerate(data.MODELS):
        for i, name in enumerate(("switch", "steady"), 1):
            *_, fixes, damage, total = rows[name, model]
            np.testing.assert_allclose(
                (fixes - damage) / total, score["delta"][i, j, 0], atol=1e-12
            )
    return rows


if __name__ == "__main__":
    print(
        "subset model resetCouldFix inactive unchanged changedStillWrong recovered allFixes allLosses decisions"
    )
    for (subset, model), counts in report().items():
        print(subset, model, *counts)

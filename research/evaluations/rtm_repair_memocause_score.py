"""R7618. Diagnose the injected cause and measure the cost of checking again."""

from collections import defaultdict

import numpy as np
import rtm_repair_memocause_policy as p

io, PINS = p.io, p.PINS
LOCK = "8b772845ba81403976c96b0827da93c4e20ece03898536c19ea862cdc36b516a"
COMMIT = "7f5365838bb3db4ec3d8afd42d9a935503f6aa7f"
DEST = p.file(7618, "score")
# 32 items, two equally likely rules, 18 units of prior mass, two half-calls.
UNIT = 32 * 2 * 18 * 2


def scenarios(t):
    yield 0, t, t, 6
    yield 1, t ^ 1, t, 3
    yield 1, t, t ^ 1, 3
    for u in range(8):
        if u // 2 != t // 2:
            yield 2, u, u, 1


def integrate(z):
    outputs = p.validate(z)
    votes = z["votes"].sum(2, dtype=np.int64)
    # Rows are indexed by first discrepancy, injected cause and total
    # discrepancies after two checks. Accumulate the two response paths
    # separately before assigning any policy's probability of a second call.
    counts = np.zeros((2, 3, 3), np.int64)
    credit = np.zeros((2, 2, 2, 2), np.int64)
    observed = defaultdict(lambda: np.zeros(3, np.int64))
    for item, rule in np.ndindex(32, 2):
        t = 2 * (item % 4) + rule
        past, recent = outputs[item // 4]
        new = (past[t], recent[t])
        sign = 1 - 2 * rule
        both = 8 + sign * votes[:, item, t, t, 0]
        for cause, a, b, weight in scenarios(t):
            old = (past[a], recent[b])
            # The oracle knows the item, true rule and the four returned
            # strings, but no source IDs, donor identity or corruption flags.
            observed[item, rule, old, new][cause] += 2 * weight
            bad = (int(old[0] != new[0]), int(old[1] != new[1]))
            pick = int(z["pick"][item, a, b])
            for s, prob in enumerate((pick, 2 - pick)):
                if not prob:
                    continue
                mass = prob * weight
                changed = bad[s]
                # Install the checked value even when it equals the old one.
                # Only a mismatch discards the unchecked record after one call.
                i, j = (t, b) if s == 0 else (a, t)
                action = (3 if changed else 1) + s
                one = 8 + sign * votes[:, item, i, j, action]
                counts[changed, cause, sum(bad)] += mass
                credit[changed, 0] += mass * one
                credit[changed, 1] += mass * both
    if not (counts.sum((0, 2)) == UNIT // 3).all():
        raise ValueError("The three causes must have the same prior probability")
    upper = sum(int(v.max()) for v in observed.values())
    return counts, credit, upper


def evaluate(z):
    counts, credit, upper = integrate(z)
    # Use a single independent second-call probability, including on matches.
    # All remaining calculations have the common denominator UNIT squared.
    exposure = counts.sum((1, 2))
    odds = np.where(
        z["continue"] < 0, exposure[1], z["continue"].astype(np.int64) * UNIT
    )
    denom = UNIT**2
    stopped = np.zeros_like(counts)
    for first in (0, 1):
        stopped[first, :, first] = counts[first].sum(1)
    confusion = np.einsum("sp,scd->pcd", UNIT - odds, stopped)
    confusion += np.einsum("sp,scd->pcd", odds, counts)
    correct = confusion.trace(axis1=1, axis2=2)
    calls = denom + exposure @ odds
    response = np.einsum("sp,smr->mpr", UNIT - odds, credit[:, 0])
    response += np.einsum("sp,smr->mpr", odds, credit[:, 1])
    # Eight prompt variants, each contributing zero, one or two half-points.
    response_unit = 16 * denom
    # Independently read the untouched records, once per rule and item.
    clean = sum(
        8 + (1 - 2 * (t % 2)) * z["votes"][:, i, :, t, t, 0].sum(axis=1)
        for i in range(32)
        for t in (2 * (i % 4), 2 * (i % 4) + 1)
    )
    if (
        not (confusion.sum(2) == denom // 3).all()
        or calls[0] != calls[4]
        or not np.array_equal(response[:, 3], clean * (response_unit // (16 * 64)))
        or (correct > upper * UNIT).any()
    ):
        raise ArithmeticError("Inconsistent classification, restoration or cost")
    passed = (
        20 * (correct[0] - correct[1]) >= denom
        and 50 * (correct[0] - correct[4]) >= denom
        and 2 * calls[0] <= 3 * denom
        and (200 * (response[:, 0] - response[:, 4]) >= -response_unit).all()
    )
    return {
        "accuracy": correct / denom,
        "calls": calls / denom,
        "confusion": confusion / (denom // 3),
        "response": response / response_unit,
        "bound": np.asarray(upper / UNIT),
        "coin": np.asarray(exposure[1] / UNIT),
        "passed": np.asarray(passed),
    }


def report():
    if LOCK != PINS[7617]:
        raise ValueError("Changed check policy")
    return {
        "run": 7618,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Classification accuracy and mean calls by policy. Confusion rows are true causes, columns are diagnoses in clean, one error and wrong tool order. Response accuracy by model, policy, edit or full logits. Bound pools indistinguishable causes before maximizing.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())

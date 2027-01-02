"""Independent scalar audit of the grid trial in physical display order."""

import math


def _sequence(values, size):
    if not isinstance(values, (list, tuple)) or len(values) != size:
        raise ValueError(f"Expected exactly {size} entries")
    return values


def _integer(value, stop):
    if type(value) is not int or not 0 <= value < stop:
        raise ValueError(f"Expected an integer in [0, {stop})")
    return value


def _outcomes(pilot, targets, held, pick):
    """Rebuild the two disjoint tables by actual setting, ignoring list order."""
    expected = {}
    for t in range(8):
        pair = _sequence(held[t], 2)
        choices = _sequence(pick[t], 2)
        for h in range(2):
            context = _integer(pair[h], 8)
            key = (t, context)
            if key in expected:
                raise ValueError("Repeated held context for one tool")
            expected[key] = _integer(choices[h], 2)

    outcomes = {}
    for step, records in enumerate((pilot, targets)):
        for row in _sequence(records, 16):
            t = _integer(row["t"], 8)
            x = _integer(row["x"], 8)
            k = _integer(row["k"], 2)
            if (t, x) not in expected or k != (expected[t, x] ^ step):
                raise ValueError("Unexpected held input or setting for this stage")
            if (t, x, k) in outcomes:
                raise ValueError("Duplicate held observation")
            if type(row["y"]) is not bool or not isinstance(row["raw"], str):
                raise ValueError("Expected an observed Boolean and raw string")
            outcomes[t, x, k] = row["y"]
    if set(outcomes) != {(t, x, k) for t, x in expected for k in (0, 1)}:
        raise ValueError("Incomplete set of held observations")
    return outcomes


def check(decisions, pilot, targets, held):
    """Recompute 64 row decisions and the separate 16 conditional decisions."""
    arms = decisions["arms"]
    if (
        not isinstance(arms, (list, tuple))
        or not all(isinstance(k, str) and k for k in arms)
        or len(set(arms)) != len(arms)
        or "positive" not in arms
    ):
        raise ValueError("Expected distinct arms including positive")
    positive = arms.index("positive")
    bits = _sequence(decisions["bits"], 8)
    layout = _sequence(decisions["layout"], 8)
    flip = _sequence(decisions["flip"], 8)
    pick = _sequence(decisions["pick"], 8)
    conditional = _sequence(decisions["conditional"], 8)
    outcomes = _outcomes(pilot, targets, _sequence(held, 8), pick)

    recheck = dict.fromkeys(("conditional", "copy", "opposite"), 0)
    for t in range(8):
        if type(flip[t]) not in (bool, int) or flip[t] not in (0, 1):
            raise ValueError("Invalid display permutation")
        for h, probs in enumerate(_sequence(conditional[t], 2)):
            for p in _sequence(probs, 2):
                if (
                    type(p) not in (float, int)
                    or not math.isfinite(p)
                    or not 0 <= p <= 1
                ):
                    raise ValueError("Invalid conditional probability")
            x, first = held[t][h], pick[t][h]
            observed = outcomes[t, x, first]
            remaining = outcomes[t, x, 1 - first]
            recheck["conditional"] += (probs[int(observed)] > 0.5) == remaining
            recheck["copy"] += observed == remaining
            recheck["opposite"] += observed != remaining

    tally = {k: dict.fromkeys(arms, 0) for k in ("hits", "both", "gains", "losses")}
    omissions = {k: [0] * 8 for k in arms}
    seen = set()
    for b, batch in enumerate(bits):
        for rows in _sequence(batch, len(arms)):
            if not all(type(v) is bool for v in _sequence(rows, 8)):
                raise ValueError("Expected Boolean predictions")
        for j, slot in enumerate(_sequence(layout[b], 4)):
            _integer(slot, 32)
            if slot in seen:
                raise ValueError("Repeated layout slot")
            seen.add(slot)
            tool, rem = divmod(slot, 4)
            x = held[tool][rem // 2]
            for arm, rows in zip(arms, batch, strict=True):
                correct = 0
                for side in (0, 1):
                    y = outcomes[tool, x, side ^ flip[tool]]
                    row = 2 * j + side
                    right = rows[row] == y
                    candidate = batch[positive][row] == y
                    correct += right
                    tally["gains"][arm] += candidate and not right
                    tally["losses"][arm] += right and not candidate
                tally["hits"][arm] += correct
                tally["both"][arm] += correct == 2
                for omitted in range(8):
                    if omitted != tool:
                        omissions[arm][omitted] += correct
    return {**tally, "omissions": omissions, "recheck": recheck}

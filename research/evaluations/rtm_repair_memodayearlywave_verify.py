"""R9116. Audit the early final query against the original seven-plus-one records."""

from itertools import combinations, product

import numpy as np


def _replay(groups, past, change, trace, stages):
    """Fix each batch from previously observed changes before reading any reply."""
    answers = {}
    offset = 0

    def receive(batch, number):
        nonlocal offset
        selected = set(map(int, batch))
        if not 1 <= len(selected) <= 4 or selected.intersection(answers):
            raise ValueError("Illegal concurrency or repeated request")
        stop = offset + len(selected)
        rows = trace[offset:stop]
        if set(rows[:, 0].tolist()) != selected or not np.all(
            stages[offset:stop] == number
        ):
            raise ValueError("Wave contains a site not determined by prior replies")
        for i, bit in rows.tolist():
            if bit != int(past[i] != change[i]):
                raise ValueError("Incorrect service response")
            answers[i] = int(bit != past[i])
        offset = stop

    def extra(limit):
        for g in range(limit):
            if answers[groups[g, 0]]:
                return groups[g, 1]
        return None

    receive(groups[:4, 0], 1)
    follow = extra(4)
    if follow is not None:
        receive([*groups[4:7, 0], follow], 2)
        waits = 2
    else:
        receive(groups[4:7, 0], 2)
        follow = extra(7)
        receive([groups[7, 0] if follow is None else follow], 3)
        waits = 3
    if offset != 8 or len(answers) != 8:
        raise ValueError("Incomplete inspection")

    result = np.zeros(64, dtype=int)
    if follow is not None and not answers[follow]:
        # A contradictory second observation disables all propagation.
        for i, bit in answers.items():
            result[i] = bit
    else:
        for group in groups:
            if group[0] in answers:
                result[group] = answers[group[0]]
    return waits, result


def _bound():
    """Every four-head first batch has an all-unchanged ambiguity witness."""
    # The only sites common to every completion are the seven group heads.
    # After four unchanged replies, any unobserved head could still be first
    # to change. Those continuations need different eighth sites.
    paths = {}
    heads = {8 * g for g in range(7)}
    for row in product((0, 1), repeat=7):
        final = 8 * row.index(1) + 1 if any(row) else 56
        paths[row] = heads | {final}
    if set.intersection(*paths.values()) != heads:
        raise AssertionError("Unexpected first-round site set")
    for first in combinations(range(7), 4):
        union = set.union(
            *(sites for row, sites in paths.items() if not any(row[g] for g in first))
        )
        if len(union.difference(8 * g for g in first)) <= 4:
            raise AssertionError("Missing ambiguity witness")
    expected = []
    for numerator in (2, 1, 3):
        total = 0
        for bits in product((0, 1), repeat=4):
            k = sum(bits)
            mass = numerator**k * (8 - numerator) ** (4 - k)
            total += mass * (2 if k else 3)
        expected.append(total / 8**4)
    rates = np.array([0.25, 0.125, 0.375])
    np.testing.assert_array_equal(expected, 2 + (1 - rates) ** 4)
    return np.asarray(expected)


def check(raw, previous, schedule):
    """Reject any counterfactual that changes a query, reply, decision or dependency."""
    past = previous["past"]
    change = previous["change"]
    n = len(change)
    shape = (n, 3, 2)
    if not n or change.shape != (*shape, 64) or past.shape != (64,):
        raise ValueError("Expected paired worlds at three change rates")
    for key, size in (("queries", (*shape, 8, 2)), ("round", (*shape, 8))):
        if raw[key].shape != size or raw[key].dtype.kind not in "iu":
            raise ValueError(f"Invalid {key} transcript")
    if raw["decision"].shape != change.shape or any(
        not np.isin(v, (0, 1)).all() for v in (past, change, raw["decision"])
    ):
        raise ValueError("Expected binary site records")
    old = previous["queries"][:, :, :, 6]
    if old.shape != raw["queries"].shape or previous["groups"].shape != (n, 8, 8):
        raise ValueError("Missing original seven-plus-one inspection")
    waits = np.empty(shape, int)
    for w in range(n):
        groups = previous["groups"][w]
        np.testing.assert_array_equal(np.sort(groups.ravel()), np.arange(64))
        for h, cause in np.ndindex(3, 2):
            loc = w, h, cause
            trace = raw["queries"][loc]
            count, result = _replay(groups, past, change[loc], trace, raw["round"][loc])
            if sorted(trace.tolist()) != sorted(old[loc].tolist()):
                raise ValueError("The set of site-response pairs changed")
            if not np.array_equal(result, raw["decision"][loc]):
                raise ValueError("Invalid propagation from a verified batch")
            waits[loc] = count
    np.testing.assert_array_equal(raw["decision"], previous["decision"][:, :, :, 6])
    np.testing.assert_array_equal(waits[:, :, 0], waits[:, :, 1])
    expected = _bound()
    adaptive = schedule["expected"][0, :, 2]
    np.testing.assert_array_equal(adaptive, np.full(3, 3.0))
    np.testing.assert_allclose(
        schedule["expected"][2, :, 2], expected, rtol=0, atol=1e-12
    )
    return {
        "expected": expected,
        "adaptive": adaptive,
        "reduction": 1 - expected / adaptive,
        "sample": waits.mean((0, 2)),
        "byCause": waits.mean(0),
        "waits": waits,
        "passed": np.asarray(5 * expected[0] <= 4 * adaptive[0]),
        "reproduced": np.asarray(True),
    }


def report():
    import rtm_repair_memodayearlywave_policy as data
    import rtm_repair_memodaywaitproof_paths as sched

    previous = data.waves.read(9109)
    if len(previous["change"]) != 256:
        raise ValueError("Expected all 1,536 original scenarios")
    checked = check(data.read(9115), previous, sched.read(9113))
    return {
        "run": 9116,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9109, 9113, 9115)],
        "layout": (
            "Batch capacity four. Rate order 25%, 12.5%, 37.5%. Expected and sample "
            "wait counts, sample means by common and independent cause, and per-world "
            "round counts. Reduction relative to the reordered adaptive schedule."
        ),
    }, checked


if __name__ == "__main__":
    import rtm_repair_memodayearlywave_policy as data

    data.io.save(data.file(9116, "verify"), *report())

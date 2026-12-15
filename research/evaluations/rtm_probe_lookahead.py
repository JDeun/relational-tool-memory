"""Two-call intervention selection with the same evidence and decoder."""

from rtm_model.discovery import Check


def neighbors(memory, observed):
    return {point for anchor in observed for point in memory._near[anchor] if point not in observed}


def partition(survivors, point):
    rejected, accepted = [], []
    for mask in survivors:
        (rejected if mask & (1 << point) else accepted).append(mask)
    return accepted, rejected


def ambiguity(survivors):
    some = every = survivors[0]
    for mask in survivors[1:]:
        some |= mask
        every &= mask
    return (some ^ every).bit_count()


def one_step(survivors, points):
    remaining = ambiguity(survivors)
    for point in points:
        zero, one = partition(survivors, point)
        if zero and one:
            remaining = min(remaining, max(ambiguity(zero), ambiguity(one)))
    return remaining


def plan(memory, observed, budget):
    immediate = memory.plan()
    if immediate is None or not immediate.discriminating:
        return immediate
    survivors = memory.survivors()
    scores = []
    for point in neighbors(memory, observed):
        zero, one = partition(survivors, point)
        if not zero or not one:
            continue
        if budget > 1:
            following = neighbors(memory, observed | {point})
            worst = max(one_step(zero, following), one_step(one, following))
        else:
            worst = max(ambiguity(zero), ambiguity(one))
        scores.append((worst, max(len(zero), len(one)), point))
    _, _, point = min(scores)
    anchor = min(anchor for anchor in observed if point in memory._near[anchor])
    return Check(memory.revision, anchor, point, immediate.epoch)

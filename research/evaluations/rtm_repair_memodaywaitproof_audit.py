"""R9114. Audit static-query schedules without using the schedule optimizer."""

import numpy as np
from rtm_repair_memodaydoublecheck_verify import _bellman


def _serial(arm, replies):
    """Run the original protocol using only the replies available after reordering."""
    history = [[] for _ in range(8)]
    conflict = False
    pending = None
    confirmed = False
    record = []
    for _ in range(8):
        if arm == 0 and not conflict:
            counts = [len(row) if all(row) else -len(row) for row in history]
            group = counts.index(_bellman(tuple(sorted(counts)))[1])
        elif arm == 2 and pending is not None:
            group = pending
            pending = None
            confirmed = True
        else:
            group = next(i for i, row in enumerate(history) if not row)
        row = history[group]
        site = 8 * group + len(row)
        if site not in replies:
            raise ValueError("A required serial probe is absent from the batch plan")
        value = replies[site]
        record.append((site, value))
        if row and row[0] != value:
            conflict = True
        row.append(value)
        if arm == 2 and value and not confirmed:
            pending = group
    decision = np.zeros(64, dtype=int)
    if not conflict and (arm != 2 or confirmed):
        for group, row in enumerate(history):
            if row:
                decision[8 * group : 8 * (group + 1)] = row[0]
    for site, value in record:
        decision[site] = value
    return record, decision


def _responses(log):
    """Encode all original paths compatible with each observed site and reply."""
    possible = [[0, 0] for _ in range(64)]
    lookup = []
    for i, row in enumerate(log.tolist()):
        answers = {}
        for j, (site, value) in enumerate(row):
            if not 0 <= site < 64 or site in answers:
                raise ValueError("Expected eight distinct sites within each path")
            if value != ((i >> (7 - j)) & 1):
                raise ValueError("Replies do not match binary product order")
            answers[site] = value
            possible[site][value] |= 1 << i
        lookup.append(answers)
    return possible, lookup


def _schedule(orders, rounds, cap, possible, lookup):
    # All paths reaching an information set must dispatch the same next batch.
    # No answer from that batch may reduce the set until all sites are fixed.
    dispatch = {}
    for i, (sites, stages) in enumerate(
        zip(orders.tolist(), rounds.tolist(), strict=True)
    ):
        if set(sites) != lookup[i].keys():
            raise ValueError("The reordered plan changed the set of required sites")
        compatible = (1 << 256) - 1
        seen = {}
        start = 0
        stage = 1
        while start < 8:
            if stages[start] != stage:
                raise ValueError("Dispatch rounds must be consecutive from one")
            stop = start + 1
            while stop < 8 and stages[stop] == stage:
                stop += 1
            if stop - start > cap:
                raise ValueError("Wave exceeds the permitted concurrency")
            # Within a simultaneous dispatch, the display order is immaterial.
            batch = tuple(sorted(sites[start:stop]))
            if dispatch.setdefault(compatible, batch) != batch:
                raise ValueError("Next dispatch depends on an unobserved reply")
            for site in batch:
                required = possible[site][0] | possible[site][1]
                if compatible & ~required:
                    raise ValueError("Speculative query outside the common site set")
            for site in batch:
                value = lookup[i][site]
                seen[site] = value
                compatible &= possible[site][value]
            stage += 1
            start = stop
        if compatible != 1 << i or seen != lookup[i]:
            raise ValueError("Reordered replies do not identify the original path")
        yield i, seen


def audit(raw, plan):
    """Validate all paths at every limit, including the branches with contradictions."""
    for x, shape in (
        (raw["log"], (3, 256, 8, 2)),
        (plan["order"], (3, 5, 256, 8)),
        (plan["round"], (3, 5, 256, 8)),
    ):
        if x.shape != shape or x.dtype.kind not in "iu":
            raise ValueError(f"Expected an integer transcript of shape {shape}")
    decisions = raw["decision"]
    if (
        decisions.shape != (3, 256, 64)
        or decisions.dtype.kind not in "biu"
        or not np.isin(decisions, (0, 1)).all()
    ):
        raise ValueError("Missing binary decisions for the three serial policies")
    for arm, log in enumerate(raw["log"]):
        possible, lookup = _responses(log)
        for h, cap in enumerate((1, 2, 4, 7, 8)):
            orders = plan["order"][arm, h]
            rounds = plan["round"][arm, h]
            for i, replies in _schedule(orders, rounds, cap, possible, lookup):
                record, decision = _serial(arm, replies)
                if not np.array_equal(record, log[i]):
                    raise ValueError("The reconstructed serial path differs")
                if not np.array_equal(decision, decisions[arm, i]):
                    raise ValueError("A final group or site decision changed")

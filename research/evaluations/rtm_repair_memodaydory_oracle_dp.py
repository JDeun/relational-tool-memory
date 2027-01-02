"""Exact optimistic hit/pending tradeoff when each group may choose its own action."""

import numpy as np


def _combine(left, right):
    """Min-plus convolution of attainable hit counts with exact integer costs."""
    result = {}
    for a, p in left.items():
        for b, q in right.items():
            hits, cost = a + b, p + q
            if hits not in result or cost < result[hits]:
                result[hits] = cost
    return result


def _scenario(groups):
    table = {0: 0}
    for group in groups:
        actions = {}
        for hits, pending in group.tolist():
            actions[hits] = min(actions.get(hits, pending), pending)
        table = _combine(table, actions)
    return table


def _winning_cost(tables, overall, full, omitted):
    # At a fixed total X, omitting scenario s leaves X - x_s hits. The
    # strict tests become independent integer caps x_s <= X - omitted[s] - 1.
    # Convolve only the capped scenario choices and require exactly X hits.
    best = None
    for total, lower in overall.items():
        if total <= full or (best is not None and lower >= best):
            continue
        capped = {0: 0}
        for table, threshold in zip(tables, omitted, strict=True):
            limit = total - threshold - 1
            choices = {x: p for x, p in table.items() if x <= limit}
            if not choices:
                break
            capped = _combine(capped, choices)
        else:
            if total in capped and (best is None or capped[total] < best):
                best = capped[total]
    return best


def solve(options, full, omitted):
    """Minimize pending over all strict wins on full and leave-one-scenario-out hits.

    options[s, group, action] holds nonnegative integer (hits, pending).
    The result is an oracle bound with no coupling between group decisions.
    """
    if (
        not isinstance(options, np.ndarray)
        or options.ndim != 4
        or options.shape[-1] != 2
        or min(options.shape) < 1
        or options.dtype.kind not in "iu"
        or (options < 0).any()
        or not isinstance(full, (int, np.integer))
        or isinstance(full, bool)
        or full < 0
        or not isinstance(omitted, np.ndarray)
        or omitted.shape != (len(options),)
        or omitted.dtype.kind not in "iu"
        or (omitted < 0).any()
    ):
        raise ValueError(
            "Expected nonnegative integer options[S,G,A,2], full and omitted[S]"
        )
    # Python ints keep sums and signed gaps exact even for unsigned source arrays.
    full = int(full)
    thresholds = omitted.tolist()
    tables = [_scenario(groups) for groups in options]
    overall = {0: 0}
    for table in tables:
        overall = _combine(overall, table)
    best = max(overall)
    # Maximizing every scenario simultaneously maximizes each omission score.
    gaps = [
        best - max(table) - threshold
        for table, threshold in zip(tables, thresholds, strict=True)
    ]
    possible = best > full and min(gaps) > 0
    winning = _winning_cost(tables, overall, full, thresholds) if possible else None
    return {
        "bestHits": best,
        "bestOmissionGaps": gaps,
        "minimumPending": min(overall.values()),
        "minimumPendingForWin": winning,
        "possible": possible,
    }

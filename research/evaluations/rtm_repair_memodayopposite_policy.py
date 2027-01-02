"""R8834. Decide from rolling delayed feedback and a single shared query stream."""

import numpy as np
import rtm_repair_memodayopposite_data as data


def _top_three(numerator, denominator, tie):
    """Count strictly better fractions, breaking exact ties by public rank."""
    left = numerator[..., :, None] * denominator[..., None, :]
    right = left.swapaxes(-1, -2)
    later = tie[..., :, None] > tie[..., None, :]
    return ((left < right) | ((left == right) & later)).sum(-1) < 3


def decide(first, groups, seen, tie, random_rank, counts):
    """Use integer evidence weights for all decisions and confidence rankings."""
    counts = np.asarray(counts, dtype=np.int64)
    old = counts[np.arange(len(first))[:, None], groups]
    new = counts[:, None, 3]
    # Doubling both terms represents a cap of exactly one half for odd totals.
    p_den = 2 * (old[..., 1] + 2)
    p_num = np.minimum(2 * (old[..., 0] + 1), p_den // 2)
    q_den = 2 * (new[..., 1] + 2)
    q_num = 2 * (new[..., 0] + 1)
    called = seen >= 0
    lower = called & (q_num * p_den < p_num * q_den)

    choices = [first]
    correct = [p_den - p_num]
    totals = [p_den]
    for take in (called, lower):
        choices.append(np.where(take, seen, first))
        correct.append(np.where(take, q_den - q_num, p_den - p_num))
        totals.append(np.where(take, q_den, p_den))

    for error in (np.minimum(q_num, q_den // 2), q_num):
        # An unobserved response has equal likelihood under either source.
        likelihood = np.where(seen == first, q_den - error, error)
        likelihood = np.where(called, likelihood, q_den // 2)
        keep = (p_den - p_num) * likelihood
        flip = p_num * (q_den - likelihood)
        choices.append(first ^ (flip > keep))
        correct.append(np.maximum(keep, flip))
        totals.append(keep + flip)

    ranked = _top_three(np.stack(correct), np.stack(totals), tie)
    choices.append(choices[-1])
    return np.stack(choices), np.concatenate((ranked, (random_rank < 3)[None]))


def _released(groups, first, seen, source):
    """Count every historical report but only probes that were actually read."""
    item = np.empty((len(first), 4, 2), dtype=np.int64)
    for group in range(3):
        selected = groups == group
        item[:, group, 0] = (selected & (first != source)).sum(-1)
        item[:, group, 1] = selected.sum(-1)
    observed = seen >= 0
    item[:, 3, 0] = (observed & (seen != source)).sum(-1)
    item[:, 3, 1] = observed.sum(-1)
    return item


def stream(public, events):
    first, second, changed, tie, random_rank = (
        public[k] for k in ("first", "second", "changed", "tie", "randomRank")
    )
    if first.shape != (64, 128, 8) or any(
        values.shape != first.shape for values in (second, changed, tie, random_rank)
    ):
        raise ValueError("Expected eight public records in every batch")
    for rank in (tie, random_rank):
        if (np.sort(rank, axis=-1) != np.arange(8)).any():
            raise ValueError("Expected a permutation of the eight ranks")
    for bits in (first, second, changed):
        if bits.dtype.kind not in "biu" or not np.isin(bits, [0, 1]).all():
            raise ValueError("Expected binary reports and version flags")

    n, steps, _ = first.shape
    groups = np.where(first != second, 0, 2 - changed.astype(np.int64))
    calls = np.empty(first.shape, dtype=np.int8)
    seen = np.empty_like(calls)
    choice = np.empty((6, *first.shape), dtype=np.int8)
    paired = np.empty_like(choice)
    counts = np.empty((n, steps, 4, 2), dtype=np.int64)
    total = np.zeros((n, 4, 2), dtype=np.int64)
    window = np.zeros((8, n, 4, 2), dtype=np.int64)
    for t in range(steps):
        source = next(events)
        u = t - data.DELAY
        if u >= 0:
            if (
                source is None
                or source.shape != (n, 8)
                or not np.isin(source, [0, 1]).all()
            ):
                raise ValueError("Missing or malformed delayed feedback")
            item = _released(groups[:, u], first[:, u], seen[:, u], source)
            total += item - window[u % 8]
            window[u % 8] = item
        elif source is not None:
            raise ValueError("Feedback before the registered delay")
        counts[:, t] = total

        order = groups[:, t] * 8 + tie[:, t]
        mask = order.argsort(-1).argsort(-1) < 3
        observed = events.send(mask[None])
        if (
            observed.shape != (1, n, 8)
            or not np.isin(observed, [-1, 0, 1]).all()
            or not np.array_equal(observed[0] >= 0, mask)
        ):
            raise ValueError("Response does not match the shared query mask")
        calls[:, t] = mask
        seen[:, t] = observed[0]
        choice[:, :, t], paired[:, :, t] = decide(
            first[:, t], groups[:, t], seen[:, t], tie[:, t], random_rank[:, t], total
        )
    return {
        "calls": calls,
        "seen": seen,
        "choice": choice,
        "paired": paired,
        "counts": counts,
    }


def report():
    with data.channel() as events:
        logs = stream(data.read(8833), events)
    return {
        "run": 8834,
        "registration": data.REG,
        "sources": [data.PINS[8833]],
        "arms": data.ARMS,
        "layout": (
            "Shared calls and responses (-1 unavailable) by stream, batch and policy. "
            "Choice and cache assignment add a leading arm. Pre-decision failures and "
            "trials cover the last eight released batches for conflict, changed agreement, "
            "stable agreement and observed probe."
        ),
    }, logs


if __name__ == "__main__":
    data.io.save(data.file(8834, "policy"), *report())

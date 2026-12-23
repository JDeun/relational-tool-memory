"""R9461. Cross the two cache regimes with full-model binary decisions."""

import numpy as np
import rtm_repair_memodaytwincache_data as h
import rtm_repair_memodaytwinnative_data as m

POLICIES = (4, 0, 3)


def left_ticks(old, probability):
    """Convert flip probabilities to left-source weights without using truth."""
    p = np.take(probability, POLICIES, axis=4).transpose(4, 1, 0, 2, 3, 5)
    if not np.isin(old, (-1, 1)).all() or not ((0 <= p) & (p <= 1)).all():
        raise ValueError("Invalid prior or flip probability")
    left = np.where(old[:, None, None, :] > 0, 1 - p, p)
    return np.rint(8 * left).astype(np.uint8)


def counts(scores, labels, tick, old, truth):
    """Count successes by site before looking up policies, keeping pairs intact."""
    n = len(old)
    shape = (2, 3, 2, 10)
    hits = np.empty((*shape, n, 2, 4), np.int16)
    context = np.empty((*shape, n, 16))
    split = np.empty((*shape, 2, 2))
    # Each site has two questions x two languages x four edges.
    language = np.arange(16) // 4 % 2
    group = 2 * language + (labels[..., 0] != labels[..., 1])
    mask = group[..., None, None] == np.arange(4)
    ctx = np.arange(32) % 16
    side = (truth[:, :, None, :] < 0).astype(np.intp)
    endpoints = np.where(old[:, None, None, :] > 0, 8, 0)
    for i, arm in np.ndindex(2, 10):
        answers = (scores[i, arm, ..., None] > 0) == labels
        table = np.sum(answers[..., None] & mask, axis=2, dtype=np.int8)
        weight = tick if arm != 9 else np.broadcast_to(endpoints, tick.shape)
        # Reduce to counts before indexing all phases. No item-sized history grid.
        value = table.sum(-1, dtype=np.int8)[weight, ctx, side]
        hits[i, :, :, arm] = value.sum(-1)
        stale = value[..., 1, :].reshape(3, 2, n, 2, 2, 16)
        context[i, :, :, arm] = stale.sum(-2).mean(-2)
        groups = table[weight[..., 1, :], ctx, side[..., 0, :]].sum(-2)
        split[i, :, :, arm] = groups.mean((2, 3)).reshape(3, 2, 2, 2)
    return hits, context, split


def contrasts(context):
    """Independently sample histories and contexts, paired across all arms."""
    rng = np.random.default_rng(946101)
    n = context.shape[-2]
    difference = context[..., :1, :, :] - context
    gain = difference.sum(-1).mean(-1)
    # Draw histories first. Keep counts small and multiply in bounded blocks.
    freq = np.empty((4096, n), np.int16)
    for row in freq:
        row[:] = np.bincount(rng.integers(n, size=n), minlength=n)
    chosen = rng.integers(16, size=(4096, 16))
    flat = np.moveaxis(difference, -2, 0).reshape(n, -1)
    draws = np.empty((4096, *gain.shape))
    for start in range(0, len(draws), 128):
        batch = slice(start, start + 128)
        subtotal = (freq[batch] @ flat).reshape(128, -1, 16)
        draws[batch] = (
            np.take_along_axis(subtotal, chosen[batch, None, :], axis=2)
            .sum(-1)
            .reshape(128, *gain.shape)
            / n
        )
    ci = np.moveaxis(np.quantile(draws, (0.025, 0.975), axis=0), 0, -1)
    return gain, ci


def costs(ns, tick, mean):
    """Raw 32-row captures and estimated 512-answer cost at realized DP weights."""
    if ns.shape != (2, 16, 9, 3, 3) or (ns <= 0).any():
        raise ValueError("Expected positive wall, CPU and peak bytes for each capture")
    wall, cpu, peak = np.moveaxis(ns, -1, 0)
    axes = (1, 2)
    timing = np.stack(
        [
            wall.mean(axes) / 1e6,
            np.median(wall, axis=axes) / 1e6,
            np.quantile(wall, 0.95, axis=axes) / 1e6,
            cpu.mean(axes) / 1e6,
            peak.max(axes),
        ],
        axis=-1,
    )
    # Charge one 32-row execution per address. No cross-institution discount.
    # The three output-only controls share the unmodified model's measured cost.
    used = ns[:, np.arange(32) % 16, tick[0, 0, :, :, 1]]
    cost = np.empty((2, 3, 3))
    cost[..., :2] = used[..., :2].sum(3).mean((1, 2)) / 1e6
    cost[..., 2] = used[..., 2].max((1, 2, 3))
    cost = cost[:, [0, 1, 2, 2, 2, 2]]
    rate = mean[:, 0, 0, :6] * 1000 / cost[..., 0]
    resource = (rate[:, :1] >= 1.1 * rate[:, 1:]) & (cost[:, :1, 2] <= cost[:, 1:, 2])
    return timing, cost, rate, resource


def gates(gain, ci, resource, restored):
    passed = (gain[:, 0, 0] >= 8) & (ci[:, 0, 0, :, 0] > 0)
    shared = gain[:, 0, 1][:, [1, 3, 4, 5, 6, 7]]
    effective = passed[:, 2] & restored
    superior = restored & passed[:, 1:].all(1) & (shared >= -1).all(1)
    return effective, superior, superior & resource.all(1)


def evaluate(scores, labels, bank, raw, ns):
    old = bank["old"]
    tick = left_ticks(old, raw["prob"])
    hits, context, split = counts(scores, labels, tick, old, bank["truth"])
    mean = context.sum(-1).mean(-1)
    gain, ci = contrasts(context)
    restored = all(
        np.array_equal(raw[k][:, :, :, :2], raw[k][:, :, :, 2:])
        for k in ("site", "copy", "reply", "prob")
    ) and all(
        np.array_equal(a[..., :2], a[..., 2:]) for a in (tick.swapaxes(-1, -2), hits)
    )
    timing, cost, rate, resource = costs(ns, tick, mean)
    effective, superior, efficient = gates(gain, ci, resource, restored)
    return {
        "tick": tick,
        "hits": hits,
        "context": context,
        "split": split,
        "mean": mean,
        "gain": gain,
        "ci": ci,
        "timing": timing,
        "cost": cost,
        "rate": rate,
        "resource": resource,
        "restored": np.asarray(restored),
        "effective": effective,
        "superior": superior,
        "efficient": efficient,
    }


def report():
    labels = m.focus.labels(m.read(9457)["index"]).reshape(16, 16, 2)
    ns = np.stack([m.read(n)["ns"] for n in (9458, 9459)])
    return {
        "run": 9461,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9453, 9454, 9457, 9458, 9459, 9460)],
        "seed": 946101,
        "arms": m.ARMS,
        "policies": [h.POLICIES[i] for i in POLICIES],
        "layout": (
            "Hits by model, policy, independent/shared errors, arm, history, twin and phase. "
            "Context counts average stale twins. Split is stale mean hits by English/Korean "
            "and agreeing/conflicting labels. Gain is shift minus each control. "
            "Timing for 32 input rows by model and arm 0-2 is mean, median, p95 wall "
            "and CPU mean ms, peak extra bytes. Cost estimates 512 answers by summing "
            "32 matched context/tick captures at independent stale DP weights per twin, "
            "then averaging wall/CPU ms and taking max extra bytes. Arms 3-5 use off "
            "model costs excluding score combination. Early heads have no timing. "
            "Rate is estimated correct per second. Resource compares shift to arms 1-5. "
            "Efficiency is conditional on these five comparisons and the cost proxies. All gates require R9462 hook checks."
        ),
    }, evaluate(m.read(9460)["scores"], labels, h.read(9453), h.read(9454), ns)


if __name__ == "__main__":
    m.io.save(m.file(9461, "score"), *report())

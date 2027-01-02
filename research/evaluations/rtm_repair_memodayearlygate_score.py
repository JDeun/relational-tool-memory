"""R9524. Paired early-exit decisions and matched-rate random selection."""

import numpy as np
import rtm_repair_memodaytwincache_data as twin
from rtm_repair_memodaytwinnative_score import POLICIES, contrasts, counts, left_ticks


def random_context(policy, labels, tick, truth):
    """R9516 inclusion probabilities, held fixed across the paired draws."""
    language = np.arange(16) // 4 % 2
    use = policy["margin"] > 0
    rate = np.stack([use[..., language == k].mean((-2, -1)) for k in (0, 1)], axis=-1)
    out = np.empty((2, 2, len(truth), 16))
    context = np.arange(32) % 16
    side = (truth < 0).astype(np.intp)
    for i in (0, 1):
        fallback = (policy["scores"][i, 2, 4, ..., None] > 0) == labels
        p = rate[i, language, None]
        for j in (0, 1):
            allowed = policy["opened"][i, j, ..., None] == labels
            table = (p * allowed + (1 - p) * fallback).sum(-2)
            sites = table[tick, context, side].reshape(len(truth), 2, 2, 16)
            out[i, j] = sites.sum(-2).mean(-2)
    return out


def gates(gain, ci, selection_gain, selection_ci, restored):
    passed = (gain[:, 0, 0] >= 8) & (ci[:, 0, 0, :, 0] > 0)
    return {
        "maintained": restored & (ci[:, 0, 0, 1, 0] > -8),
        "effective": restored & passed[:, 2],
        "superior": restored & passed[:, 1:].all(1) & (gain[:, 0, 1, 1:] >= -1).all(1),
        "selective": restored & (selection_gain >= 8) & (selection_ci[..., 0] > 0),
    }


def evaluate(policy, labels, bank):
    old, truth = bank["old"], bank["truth"]
    tick = left_ticks(old, bank["prob"])
    hits, context, split = counts(policy["scores"], labels, tick, old, truth)
    gain, ci = contrasts(context)
    restored = (
        all(
            np.array_equal(bank[k][:, :, :, :2], bank[k][:, :, :, 2:])
            for k in ("site", "copy", "reply", "prob")
        )
        and np.array_equal(tick[..., :2, :], tick[..., 2:, :])
        and np.array_equal(hits[..., :2], hits[..., 2:])
    )
    random = random_context(policy, labels, tick[0, 0, :, :, 1], truth)
    selection_gain, selection_ci = contrasts(
        np.stack((context[:, 0, 0, :2], random), axis=2)
    )
    sel = selection_gain[..., 1]
    bounds = selection_ci[..., 1, :]
    return {
        "tick": tick,
        "hits": hits,
        "context": context,
        "mean": context.sum(-1).mean(-1),
        "split": split,
        "gain": gain,
        "ci": ci,
        "restored": np.asarray(restored),
        "randomContext": random,
        "selectionGain": sel,
        "selectionCI": bounds,
        **gates(gain, ci, sel, bounds, restored),
    }


def report():
    import rtm_repair_memodayearlygate_data as m

    labels = m.focus.labels(m.read(9518)["index"]).reshape(16, 16, 2)
    return {
        "run": 9524,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9518, 9519, 9523)],
        "arms": m.ARMS,
        "policies": [twin.POLICIES[i] for i in POLICIES],
        "seed": 946101,
        "layout": (
            "R9490 count axes. Primary paired comparisons use independent stale DP. "
            "Random context expectations keep each language's inclusion rate fixed. "
            "Selection gains and intervals compare early and terminal routes against "
            "their corresponding random expectations. All gates require R9525 checks."
        ),
    }, evaluate(m.read(9523), labels, m.read(9519))


if __name__ == "__main__":
    import rtm_repair_memodayearlygate_data as m

    m.io.save(m.file(9524, "score"), *report())

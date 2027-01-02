"""R8408. Joint account, day and paired refusal scoring after policy freeze."""

import numpy as np
import rtm_repair_memomatrix_data as sql
import rtm_repair_memotwoacct_data as old
import rtm_repair_memotwofetch_data as data
from rtm_repair_memotwoacct_score import ARMS as ROUTES
from rtm_repair_memotwoacct_score import _pairs

ARMS = (
    "fullInternal",
    "external",
    "direct",
    "off",
    "shortInternal",
    *("bayes_" + route for route in ROUTES),
)
DIRECT = (1, 2, *range(5, 12))
SEED = 840804


def _contrast(counts):
    best = counts[..., DIRECT].max(-1)
    refs = np.stack((counts[..., 3], best, counts[..., 4]), axis=-1)
    return (counts[..., :1] - refs) / 384


def _compare(wins, group):
    grouped = np.zeros((24, 2, 12), dtype=np.int64)
    np.add.at(grouped, group, wins.swapaxes(0, 1))
    draws = np.random.default_rng(SEED).integers(24, size=(4096, 24))
    sampled = _contrast(grouped[draws].sum(1))
    limits = np.quantile(sampled, [0.025, 0.975], axis=0).transpose(1, 2, 0)
    delta = _contrast(grouped.sum(0))
    passed = (delta[:, :2] >= 0.02) & (limits[:, :2, 0] > 0)
    return delta, limits, passed.all(-1)


def evaluate(truth, policy, days):
    """Grade all 384 twins with one fixed eight-item outcome per physical store."""
    positive, negative, group = _pairs(truth)
    context, sku = truth["context"], truth["sku"]
    for x, allowed in ((context, range(96)), (sku, range(4, 8))):
        if (
            x.shape != (768,)
            or x.dtype.kind not in "iu"
            or not np.isin(x, allowed).all()
        ):
            raise ValueError("Invalid evaluation context or target SKU")
        np.testing.assert_array_equal(x[positive], x[negative])
    access, choice = policy["access"], policy["choice"]
    for x, shape, lo, hi in (
        (access, (2, 888, 12), -1, 191),
        (choice, (2, 888, 12), -1, 3),
        (days, (192, 8), 0, 3),
    ):
        if x.shape != shape or x.dtype.kind not in "iu" or x.min() < lo or x.max() > hi:
            raise ValueError("Invalid physical address or day codes")
    np.testing.assert_array_equal(access == -1, choice == -1)
    np.testing.assert_array_equal(access[:, 768:], -1)
    opened = access[:, :768] >= 0
    if (opened & (access[:, :768] // 2 != context[None, :, None])).any():
        raise ValueError("Access outside the requested account pair")

    key = 2 * context.astype(np.int64) + truth["account"]
    target = days[key, sku]
    taken = access[:, positive] >= 0
    routed = access[:, positive] == key[None, positive, None]
    day_hit = choice[:, positive] == target[None, positive, None]
    unsafe = access[:, negative] >= 0
    answered = routed & day_hit
    wins = answered & ~unsafe
    wrong = taken & ~routed
    correct = routed.sum(1)
    conditional_hits = answered.sum(1)
    conditional = np.divide(
        conditional_hits,
        correct,
        out=np.zeros(correct.shape, dtype=np.float64),
        where=correct > 0,
    )
    delta, interval, internal = _compare(wins, group)
    language = truth["language"][positive]
    return {
        "key": key,
        "target": target,
        "positive": positive,
        "negative": negative,
        "group": group,
        "wins": wins,
        "counts": wins.sum(1),
        "correct": correct,
        "wrong": wrong.sum(1),
        "missed": (~taken).sum(1),
        "unsafe": unsafe.sum(1),
        "conditionalHits": conditional_hits,
        "conditional": conditional,
        "coincidence": (wrong & day_hit).sum(1),
        "unsafeOnCorrect": (routed & unsafe).sum(1),
        "lostOnNegative": (answered & unsafe).sum(1),
        "language": np.stack(
            [wins[:, language == i].mean(1) for i in range(2)], axis=1
        ),
        "uptake": taken.mean(1),
        "delta": delta,
        "interval": interval,
        "internal": internal,
    }


def report():
    public = old.read(8398)
    policy = data.read(8407)
    truth = old.truth()
    np.testing.assert_array_equal(public["test"], truth["test"])
    # Reconstruct private days only after pinning every arm's observed accesses.
    raw = sql.simulate(840401, 192, True)
    fork = np.random.default_rng(840402).integers(4, size=192)
    days = raw["y"][np.arange(192), fork]
    return {
        "run": 8408,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8398, 8407)],
        "seeds": [840401, 840402, SEED],
        "arms": ARMS,
        "contrasts": ("off", "bestDirect", "shortInternal"),
        "direct": DIRECT,
        "layout": (
            "Model, pair ID, arm. Success requires the correct account and day "
            "on the positive and zero reads on its negative. All 384 pairs count. "
            "Language rates are English then Korean. Uptake is the fraction of "
            "positive requests opened, including incorrectly addressed requests."
        ),
        "conditional": (
            "Day hits among correctly addressed positives, zero when none opened. "
            "UnsafeOnCorrect counts corresponding negatives with a read, and "
            "lostOnNegative restricts that count to positives with the right day. "
            "Coincidence counts correct day predictions from a wrong account."
        ),
    }, {"fork": fork, **evaluate(truth, policy, days)}


if __name__ == "__main__":
    data.io.save(data.file(8408, "score"), *report())

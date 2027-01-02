"""R9150. Correct actions per second when a batch serves both tenants."""

import numpy as np
import rtm_repair_memodaypaircost_measure as data


def grade(raw, policy, labels):
    scores = raw["scores"].astype(float)
    ticks = raw["ticks"]
    if (
        scores.shape != (32, 4, 2, 2, 4)
        or not np.isfinite(scores).all()
        or ticks.shape != (32, 4, 2, 2)
        or ticks.dtype != np.int64
        or np.any(ticks <= 0)
        or np.any(ticks[..., 1] <= ticks[..., 0])
    ):
        raise ValueError("Expected finite scores and positive nanosecond timer windows")

    # R9146 groups both languages within each policy, with tenant before
    # policy. The timed run returns both tenants together for each policy.
    reference = policy["scores"][0, [0, 6, 1, 7]].astype(float)
    if reference.shape != (4, 2, 64, 4) or not np.isfinite(reference).all():
        raise ValueError("Missing clean scores from R9146")
    reference = reference.reshape(4, 2, 32, 2, 4).transpose(2, 0, 1, 3, 4)
    if not np.array_equal(scores > 0, reference > 0):
        raise ValueError("Timed actions differ from R9146")
    error = np.max(np.abs(scores - reference), axis=(0, 2, 3, 4))

    sign = policy["direction"][0]
    if (
        labels.shape != (64, 4)
        or not np.isin(labels, (0, 1)).all()
        or sign.shape != (2, 64)
        or not np.isin(sign, (-1, 1)).all()
        or not np.array_equal(sign[0], -sign[1])
    ):
        raise ValueError("Expected binary labels and complementary clean relations")
    target = sign[..., None] * (2 * labels.astype(int) - 1) > 0
    truth = target.reshape(2, 32, 2, 4).transpose(1, 0, 2, 3)
    correct = (scores > 0) == truth[:, None]
    by_policy = correct.sum(axis=(2, 3, 4))
    hits = by_policy.sum(axis=0)
    both = correct.all(axis=2).sum(axis=(0, 2, 3))

    # One timing window covers 16 actions. Difference the counters before
    # unit conversion so the precision of the original clocks is preserved.
    ns = ticks[..., 1] - ticks[..., 0]
    p50, p95 = np.quantile(ns, [0.5, 0.95], axis=0, method="linear") / 1e6
    seconds = ns.sum(axis=0) / 1e9

    # Each draw preserves the paired reports, clocks and arms. Recompute
    # aggregate throughput from total hits and total seconds in every draw.
    draw = np.random.default_rng(915005).integers(32, size=(4096, 32))
    sampled_hits = by_policy[draw].sum(axis=1)
    if np.any(hits == 0) or np.any(sampled_hits[:, 1:] == 0):
        raise ValueError("No correct responses in a throughput denominator")
    sampled_seconds = ns[draw].sum(axis=1) / 1e9
    sampled_rates = sampled_hits[..., None] / sampled_seconds
    sampled_ratio = sampled_rates[:, :1] / sampled_rates[:, 1:]
    ci = np.moveaxis(
        np.quantile(sampled_ratio, [0.025, 0.975], axis=0, method="linear"), 0, -1
    )
    rates = hits[:, None] / seconds
    ratio = rates[:1] / rates[1:]
    passed = (
        (hits[0] >= hits[1:] - 4)
        & np.all(ratio >= 1.05, axis=1)
        & np.all(ci[..., 0] > 1.0, axis=1)
        & (p95[0, 0] <= 1.05 * p95[1:, 0])
    )
    return {
        "hits": hits,
        "both": both,
        "maxError": error,
        "p50": p50,
        "p95": p95,
        "seconds": seconds,
        "correctPerSecond": rates,
        "msPerCorrect": 1000 * seconds / hits[:, None],
        "ratio": ratio,
        "ci": ci,
        "passed": passed,
    }


def report():
    return {
        "run": 9150,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9144, 9146, 9149)],
        "seed": 915005,
        "layout": (
            "Arms internal, direct 16, erased, direct 17. Hits out of 512, both "
            "tenants correct out of 256 reports, maximum raw score error vs R9146 "
            "by arm. Batch p50 and p95 in ms over 32 batches of 16 actions, total "
            "seconds and per-correct metrics by arm then wall and process CPU. "
            "Internal correct actions per second divided by each comparator's "
            "rate in order direct 16, erased, direct 17, then clock. CI last "
            "axis lower and upper paired 95% bounds across 4096 resamples of "
            "32 policies. Each draw keeps both tenants and translations together. "
            "Passed flags are separate for each comparator."
        ),
    }, grade(data.read(9149), data.source.read(9146), data.source.labels())


if __name__ == "__main__":
    data.io.save(data.file(9150, "score"), *report())

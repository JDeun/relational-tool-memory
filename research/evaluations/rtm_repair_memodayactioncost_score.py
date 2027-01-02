"""R9107. Matched CPU and elapsed cost per correct tenant action."""

import numpy as np
import rtm_repair_memodayactioncost_measure as data


def grade(raw, policy, labels):
    scores = raw["scores"].astype(float)
    ticks = raw["ticks"]
    if (
        scores.shape != (32, 2, 3, 2, 4)
        or ticks.shape != (32, 2, 3, 2, 2)
        or not np.isfinite(scores).all()
        or not np.isfinite(ticks).all()
        or not (ticks[..., 1] > ticks[..., 0]).all()
    ):
        raise ValueError("Expected finite scores and positive durations for each batch")

    # R9100 stored arm, tenant, policy-language, report. Align the two languages
    # inside each policy before matching against the timed eight-report batches.
    reference = policy["scores"][0, [1, 5, 0]].astype(float)
    reference = reference.reshape(3, 2, 32, 2, 4).transpose(2, 1, 0, 3, 4)
    if not np.isfinite(reference).all() or not np.array_equal(
        scores > 0, reference > 0
    ):
        raise ValueError("Timed decisions differ from R9100")
    error = np.max(np.abs(scores - reference), axis=(0, 1, 3, 4))

    sign = policy["direction"][0]
    if (
        labels.shape != (64, 4)
        or not np.isin(labels, [0, 1]).all()
        or sign.shape != (2, 64)
        or not np.isin(sign, [-1, 1]).all()
        or not np.array_equal(sign[0], -sign[1])
    ):
        raise ValueError("Expected binary labels and complementary clean relations")
    target = sign[..., None] * (2 * labels.astype(int) - 1) > 0
    truth = target.reshape(2, 32, 2, 4).transpose(1, 0, 2, 3)
    correct = (scores > 0) == truth[:, :, None]
    by_policy = correct.sum(axis=(1, 3, 4))
    hits = by_policy.sum(axis=0)
    both = correct.all(axis=1).sum(axis=(0, 2, 3))

    # Each clock gives 64 observations per arm. Preserve timer precision by
    # differencing the original nanosecond counters before converting units.
    ns = ticks[..., 1] - ticks[..., 0]
    p50, p95 = np.quantile(ns, [0.5, 0.95], axis=(0, 1), method="linear") / 1e6
    policy_ns = ns.sum(axis=1)
    seconds = policy_ns.sum(axis=0) / 1e9

    # The same policy draws index correct counts and run times for all paths.
    # Take ratios of aggregate throughputs, never the mean of batch ratios.
    draw = np.random.default_rng(910705).integers(32, size=(4096, 32))
    sampled_hits = by_policy[draw].sum(axis=1)
    if np.any(hits == 0) or np.any(sampled_hits[:, 1:] == 0):
        raise ValueError("No correct responses in a throughput denominator")
    sampled_seconds = policy_ns[draw].sum(axis=1) / 1e9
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
        "run": 9107,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9097, 9100, 9106)],
        "seed": 910705,
        "layout": (
            "Arms amplified internal, direct s f, erased. Hits out of 512, both "
            "tenants right out of 256, and max absolute raw score error vs R9100 "
            "by arm. Batch p50 and p95 in ms over 64 eight-report batches, total "
            "seconds and both per-correct metrics by arm then wall vs process CPU. "
            "Ratio of correct actions/s and CI by comparator (direct, erased) "
            "then clock. CI last axis lower and upper paired 95% bounds across "
            "4096 resamples of 32 policies, keeping both tenants and translations "
            "together. Passed flags are separate for each comparator."
        ),
    }, grade(data.read(9106), data.source.read(9100), data.source.labels())


if __name__ == "__main__":
    data.io.save(data.file(9107, "score"), *report())

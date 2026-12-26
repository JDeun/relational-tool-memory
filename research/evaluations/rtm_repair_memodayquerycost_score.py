"""R9167. Paired costs for one institution with no diagnostic second branch."""

import numpy as np
import rtm_repair_memodayquerycost_measure as data


def grade(raw, policy, labels):
    score = raw["scores"]
    ticks = raw["ticks"]
    if (
        score.shape != (32, 4, 10)
        or not np.isfinite(score).all()
        or ticks.shape != (32, 4, 3, 2, 2)
        or ticks.dtype != np.int64
        or (ticks[..., 1] <= ticks[..., 0]).any()
    ):
        raise ValueError("Invalid request capture")
    target = policy["direction"][0, 0, :, None] * (2 * labels.astype(int) - 1) > 0
    reference = policy["scores"][0, [0, 4, 1, 6], 0]
    if (
        target.shape != (64, 4)
        or reference.shape != (4, 64, 4)
        or not np.isfinite(reference).all()
    ):
        raise ValueError("Invalid replay")
    single = raw["single"]
    rows = np.arange(64)

    def select(values):
        return np.concatenate(
            (
                values[..., rows, single.ravel()].reshape(-1, 32, 2),
                values.reshape(-1, 32, 8),
            ),
            axis=2,
        ).transpose(1, 0, 2)

    def split(array, op):
        return np.stack(
            [op(array[..., :2], axis=2), op(array[..., 2:], axis=2)], axis=1
        )

    counts = split((score > 0) == select(target), np.sum)
    hits = counts.sum(0)
    old = select(reference)
    mismatch = split((score > 0) != (old > 0), np.sum).sum(0)
    error = split(np.abs(score - old), np.max).max(0)
    ns = ticks[..., 1] - ticks[..., 0]
    modes = [ns[:, :, :2].transpose(0, 2, 1, 3).reshape(64, 4, 2), ns[:, :, 2]]
    p50, p95 = (
        np.stack([np.quantile(x, [0.5, 0.95], axis=0) for x in modes], axis=1) / 1e6
    )
    times = np.stack((ns[:, :, :2].sum(2), ns[:, :, 2]), axis=1)
    seconds = times.sum(0) / 1e9
    actions = np.array([64, 256])
    rates = hits[..., None] / seconds
    draw = np.random.default_rng(916705).integers(32, size=(4096, 32))
    sampled = counts[draw].sum(1)[..., None] / (times[draw].sum(1) / 1e9)
    if (hits <= 0).any() or (sampled[:, :, 1:] <= 0).any():
        raise ValueError("Undefined throughput or cost")
    ratio = rates[:, :1] / rates[:, 1:]
    ci = np.moveaxis(
        np.quantile(sampled[:, :, :1] / sampled[:, :, 1:], [0.025, 0.975], axis=0),
        0,
        -1,
    )
    rss = np.median(raw["peak"][:, :, -1], axis=0)
    passed = (
        (hits[:, :1] >= hits[:, 1:] - 0.01 * actions[:, None])
        & (ratio >= 1.05).all(-1)
        & (ci[..., 0] > 1).all(-1)
        & (p95[:, :1, 0] <= 1.05 * p95[:, 1:, 0])
        & (rss[0] <= 1.05 * rss[1:])
    )
    return {
        "hits": hits,
        "mismatch": mismatch,
        "maxError": error,
        "p50": p50,
        "p95": p95,
        "seconds": seconds,
        "throughput": actions[:, None, None] / seconds,
        "rates": rates,
        "msPerCorrect": 1000 / rates,
        "rss": rss,
        "ratio": ratio,
        "ci": ci,
        "passed": passed,
    }


def report():
    return {
        "run": 9167,
        "registration": data.REG,
        "sources": [data.PINS[k] for k in (9155, 9159, 9166)],
        "seed": 916705,
        "arms": data.ARMS,
        "layout": "Single (64) and batch (32 x 8), then method. Wall and process CPU clocks. Latencies per request in ms. Throughput actions/s and rates correct actions/s. Median process high water in bytes. Query divided by each alternative with paired policy bootstrap 95% intervals. Mismatches and maximum score error against R9159. A comparison must pass both modes.",
    }, grade(data.read(9166), data.source.read(9159), data.source.labels())


if __name__ == "__main__":
    data.io.save(data.file(9167, "score"), *report())

"""R8773. Cost-aware gains and recovery across independent streams."""

import numpy as np
import rtm_repair_memodayadaptive_data as data
from rtm_repair_memodayadaptive_policy import category


def estimate(gains):
    idx = np.random.default_rng(877049).integers(48, size=(4096, 48))
    return np.quantile(gains[:, idx].mean(2), [0.025, 0.975], axis=1).T


def reference(public, truth):
    # Conditional on the registered category alone, for a known environment.
    p, q = data.REGIMES[truth["regime"]].transpose(2, 0, 1)
    group = category(public["first"], public["second"], public["changed"])
    risk = np.where(
        group == 0, 0.5, np.where(group == 1, (1 + 15 * p[..., None]) / 17, 1 / 17)
    )
    gain = np.maximum(0, risk - q[..., None])
    top = np.sort(gain, axis=2)[:, :, -3:]
    return np.asarray([(1 - risk).sum() + top.sum(), (top > 0).sum()])


def summarize(public, logs, truth):
    correct = logs["choice"] == truth["source"]
    counts = np.stack([correct, logs["calls"], logs["use"]])
    per_stream = counts.sum((3, 4))
    utility = per_stream[0] - 0.1 * per_stream[1]
    gains = (
        np.vstack(
            [per_stream[0, 5] - per_stream[0, [2, 3, 4]], utility[6] - utility[5]]
        )
        / 1024
    )
    interval = estimate(gains)
    hits, calls, used = per_stream.sum(2)
    regime = truth["regime"]
    prior = np.zeros_like(regime, dtype=bool)
    prior[:, 32:] = regime[:, :-32] == 3
    recovery = prior & (regime <= 1)
    stage = np.arange(128) % 32

    def pool(cond):
        return counts[:, :, cond].sum((2, 3))

    start = recovery & (stage < 8)
    end = recovery & (stage >= 24)
    return {
        "perStream": per_stream,
        "hits": hits,
        "calls": calls,
        "used": used,
        "utility": utility.sum(1),
        "delta": gains.mean(1),
        "interval": interval,
        "regime": np.stack([pool(regime == r) for r in range(4)]),
        "recovery": np.stack([pool(start), pool(end)]),
        "episodes": np.asarray(start.sum() // 8),
        "knownRates": reference(public, truth),
        "explorePass": np.asarray(
            (interval[:3, 0] > 0).all() and 5 * calls[5] <= 4 * calls[2]
        ),
        "costPass": np.asarray(interval[3, 0] > 0),
    }


def report():
    return {
        "run": 8773,
        "registration": data.REG,
        "sources": [data.PINS[k] for k in range(8770, 8773)],
        "arms": data.ARMS,
        "layout": "Outcomes, calls and adoptions per arm. Intervals for explore vs ordered/cumulative/rolling accuracy and cost vs explore net utility per policy. Regime and recovery axes precede count type and arm. Reference is a conditional expectation, not a realized method.",
    }, summarize(*map(data.read, range(8770, 8773)))


if __name__ == "__main__":
    data.io.save(data.file(8773, "score"), *report())

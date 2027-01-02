"""R8774. Rebuild delayed decisions, costs and recovery from independent counts."""

import numpy as np
import rtm_repair_memodayadaptive_data as data
from rtm_repair_memodayadaptive_check import check


def verify(public, logs, truth, score):
    audited = check(public, logs, truth)
    eq = np.testing.assert_array_equal
    close = np.testing.assert_allclose
    sign = logs["choice"] == truth["source"]
    counts = np.stack([sign, logs["calls"], logs["use"]]).astype(np.int64)
    raw = counts.reshape(3, 7, 48, -1).sum(3)
    eq(raw, score["perStream"])
    hits, calls, used = raw.sum(2)
    for k, r in zip(("hits", "calls", "used"), (hits, calls, used), strict=True):
        eq(score[k], r)
    eq(calls[:3], [0, 18432, 18432])
    close(score["utility"], hits - calls / 10)
    gain = (
        np.column_stack(
            [
                *(raw[0, 5] - raw[0, k] for k in (2, 3, 4)),
                raw[0, 6] - raw[0, 5] - (raw[1, 6] - raw[1, 5]) / 10,
            ]
        )
        / 1024
    )
    idx = np.random.default_rng(877049).integers(48, size=4096 * 48).reshape(-1, 48)
    multi = np.stack([np.bincount(row, minlength=48) for row in idx])
    ci = np.percentile(multi @ gain / 48, [2.5, 97.5], axis=0).T
    close(score["delta"], gain.mean(0), atol=1e-14)
    close(score["interval"], ci, atol=1e-14)
    eq(score["explorePass"], np.min(ci[:3, 0]) > 0 and 5 * calls[5] <= 4 * calls[2])
    eq(score["costPass"], ci[3, 0] > 0)
    regimes = truth["regime"][:, ::32]
    eq(np.sort(regimes, axis=1), np.tile(np.arange(4), (48, 1)))
    eq(truth["regime"], regimes.repeat(32, axis=1))
    by_env = np.zeros((4, 3, 7), int)
    recovery = np.zeros((2, 3, 7), int)
    episodes = 0
    expected = 0.0
    n = 0
    for i, envs in enumerate(regimes):
        for j, e in enumerate(envs):
            s = slice(j * 32, j * 32 + 32)
            panel = counts[:, :, i, s]
            by_env[e] += panel.sum((2, 3))
            if j and envs[j - 1] == 3 and e in (0, 1):
                recovery[0] += panel[:, :, :8].sum((2, 3))
                recovery[1] += panel[:, :, -8:].sum((2, 3))
                episodes += 1
            p, q = data.REGIMES[e]
            conflict = public["first"][i, s] != public["second"][i, s]
            switched = public["changed"][i, s] * p
            risk = np.where(
                conflict, 0.5, ((1 - switched) * 0.04 + switched * 0.64) / 0.68
            )
            ranked = np.sort(risk, axis=1)[:, ::-1]
            useful = ranked[:, :3] > q
            n += useful.sum()
            ranked[:, :3][useful] = q
            expected += np.sum(1 - ranked)
    close(score["knownRates"], [expected, n])
    eq(score["regime"], by_env)
    eq(score["recovery"], recovery)
    eq(score["episodes"], episodes)
    return {
        "audited": audited,
        "episodes": np.asarray(episodes),
        "passed": np.asarray([score["explorePass"], score["costPass"]]),
    }


def report():
    return {
        "run": 8774,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8770, 8774)],
        "layout": "Decisions and SQL results audited. Separate verdicts for exploration and the ten-percent cost margin.",
    }, verify(*map(data.read, range(8770, 8774)))


if __name__ == "__main__":
    data.io.save(data.file(8774, "verify"), *report())

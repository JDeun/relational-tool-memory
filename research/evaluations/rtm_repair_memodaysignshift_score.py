"""R9045. Score by independent graph, preserving both paired episodes."""

import numpy as np
import rtm_repair_memodaysignshift_data as data


def targets():
    b = np.empty((4, 24, 2, 128, 8), np.int64)
    expected = np.empty((4, 24, 8, 8), np.int64)
    for r, j in np.ndindex(4, 24):
        base = 90420000 + 1000 * j
        group, sign = data.structure(base, r)
        expected[r, j] = np.outer(sign, sign) * (group[:, None] == group[None, :])
        # Recover group faults from SQL truth compared with the public report.
        hidden = data.sql.hidden(
            128, base + 100 * (r + 1) + 12, *data.RATES[r], group, sign
        )
        with data.sql.Service(hidden) as db:
            _, report = db.observe()
            outcome = report ^ db.truth()
            np.testing.assert_array_equal(
                outcome, np.broadcast_to(outcome[..., :1], outcome.shape)
            )
            b[r, j] = outcome[..., 0]
    return b, expected


def summarize(lock, b, expected):
    if lock["pred"].shape != (4, 24, 6, 2, 128, 8) or b.shape != (4, 24, 2, 128, 8):
        raise ValueError("Unexpected dimensions")
    by_graph = (lock["pred"] == b[:, :, None]).mean((-1, -2, -3)) * 64
    gain = by_graph[:, :, :1] - by_graph
    delta = gain.mean(1)
    ix = np.random.default_rng(904505).integers(24, size=(4096, 24))
    ci = np.moveaxis(np.quantile(gain[:, ix, :].mean(2), [0.025, 0.975], axis=1), 0, -1)
    wins = (delta[1] >= 1) & (ci[1, :, 0] > 0)
    passed = bool(delta[0, 1] >= -0.5 and wins[1:3].all())
    x = lock["matrix"]
    classified = (x > 0.5).astype(int) - (x < -0.5).astype(int)
    mask = np.triu(np.ones((8, 8), dtype=bool), 1)
    edge = (classified == expected[:, :, None])[..., mask].mean((1, 3))
    return {
        "hits": by_graph.mean(1),
        "delta": delta,
        "ci": ci,
        "edge": edge,
        "passed": np.asarray(passed),
        "strong": np.asarray(passed and wins[3:].all()),
    }


def report():
    return {
        "run": 9045,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9042, 9044)],
        "seed": 904505,
        "arms": data.ARMS,
        "layout": "Mean hits per 64 answers. Signed-edge agreement over all 28 off-diagonal pairs. 24 independent graph clusters, paired twins kept together.",
    }, summarize(data.read(9044), *targets())


if __name__ == "__main__":
    data.io.save(data.file(9045, "score"), *report())

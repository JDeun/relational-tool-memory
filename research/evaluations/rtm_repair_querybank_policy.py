"""R7171. Freeze the query-conditioned choices and equally informed controls."""

import numpy as np
import rtm_repair_freshtrust_policy as previous
import rtm_repair_querybank_data as src
from rtm_repair_deferkeep_policy import READERS as OLD

io, PINS, REG, base = src.io, src.PINS, src.REG, previous.base
DEST = src.file(7171, "policy")
METHODS = (
    "off",
    "native",
    "episodeOnly",
    "pastPlusU",
    "negative",
    "unattenuated",
    "lateFused",
    "queryPlusU",
    "lateU",
    *base.METHODS[6:18],
    "learned",
    "pooled",
    "individual",
    "e",
    "u+e",
    *(
        f"{site}+{gain}{value}"
        for site, value in (
            ("off", "u"),
            ("native", "u"),
            ("off", "s"),
            ("off", "e"),
            ("off", "(u+e)"),
            ("off+4u", "e"),
        )
        for gain in base.GAINS
    ),
)
READERS = ("lateFused", *OLD[1:23], "queryPlusU", "lateU")
DIRECT = (0, 1, *range(9, 50))


def restoration(logits, group, ordinary, changed):
    if (
        logits.shape != (20, 128, 2, 2)
        or group.shape != (128,)
        or ordinary.shape != (24,)
        or changed.shape != (24,)
    ):
        raise ValueError("Missing local or ordinary controls")
    actual = logits[18:20]
    expected = np.stack([logits[7 + (group == 2), np.arange(128)], logits[7]])
    return np.array(
        [
            *abs(actual.astype(float) - expected).max(axis=(1, 2, 3)),
            abs(ordinary).max(),
            *(base.vote(base.margin(actual)) != base.vote(base.margin(expected))).sum(
                1
            ),
            changed.sum(),
        ]
    )


def decide(raw, labels, rows, order, variant, group, signal):
    checks = restoration(
        raw["logits"],
        group,
        raw["ordinaryError"],
        raw["ordinaryFirst"] != raw["ordinaryLast"],
    )
    m = base.margin(raw["logits"])
    pooled, single = base.geometry(raw["hidden"], labels, order, variant)
    s = signal[:4]
    u = rows[:4, -1]
    e = (raw["episode"][7, :, 0, 0] - raw["episode"][7, :, 1, 0]) / 2
    g = np.asarray(base.GAINS)[:, None]
    external = np.vstack(
        [
            m[0] + g * u[0],
            m[1] + g * u[0],
            m[0] + g * s[0],
            m[0] + g * e,
            m[0] + g * (u[0] + e),
            m[0] + 4 * u[0] + g * e,
        ]
    )
    values = np.vstack(
        [m[:8], m[11], rows[0], s[0], pooled[0], single[0], e, u[0] + e, external]
    )
    if values.shape != (50, 128) or not np.isfinite(values).all():
        raise ValueError("Bad comparison bank")
    by_state = np.concatenate(
        [
            m[[6, 15, 16, 17], None],
            rows[:4],
            m[0] + np.array([0, *base.GAINS])[None, :, None] * u[:, None],
            s[:, None],
            m[0] + g * s[:, None],
            m[7:11, None],
            m[11:15, None],
        ],
        axis=1,
    )
    return values, base.vote(by_state).astype(np.int8), checks


def report():
    data = io.load(src.DEST, PINS[7168])
    route = data["index"][:, :2].copy()
    h = data["historyIndex"]
    labels, weights, rows = base.readers(
        data["historyExample"], data["example"], route, data["receipt"], h
    )
    signal = previous.strength(data["gram"], route, rows, data["beta"])
    results = []
    for j, name in enumerate(src.MODELS):
        raw = io.load(src.file(7169 + j, name), PINS[7169 + j])
        results.append(
            decide(raw, labels, rows, data["order"], h[:, 3], route[:, 0], signal)
        )
    values, bank, checks = (np.stack(x) for x in zip(*results, strict=True))
    passed = (checks[:, :3] <= 0.002).all(1) & (checks[:, 3:] == 0).all(1)
    return {
        "run": 7171,
        "registration": REG,
        "sources": [PINS[n] for n in (7168, 7169, 7170)],
        "methods": METHODS,
        "readers": READERS,
        "direct": DIRECT,
        "layout": "Values by backbone, method and request. Bank of decisions for transfer by model, four signed receipt states, reader and request. Episode projection e is signed for each display and reduced to half their difference. Only the fixed routes are used.",
    }, {
        "values": values,
        "choice": base.vote(values).astype(np.int8),
        "bank": bank,
        "checks": checks,
        "passed": passed,
        "labels": labels,
        "weight": weights,
        "readers": rows,
        "signal": signal,
    }


if __name__ == "__main__":
    io.save(DEST, *report())

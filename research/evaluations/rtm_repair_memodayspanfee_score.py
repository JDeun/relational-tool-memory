"""R9218. Price the additional branch against savings at the observation layer."""

import numpy as np
import rtm_repair_memodayspanfee_measure as m


def amortize(price, gain):
    if not np.isfinite(price).all() or not np.isfinite(gain).all() or (price < 0).any():
        raise ValueError("Invalid timing")
    result = np.full_like(gain, -1, dtype=np.int64)
    positive = gain > 0
    result[positive] = np.ceil(price[positive] / gain[positive]).astype(int)
    return result


def grade(raw, policy, public, sql, metrics):
    target = policy["pred"][0, [0, 4]]
    limits = public["limit"][:, None, :]
    steady = bool(
        np.array_equal(raw["singles"], target)
        and np.array_equal(raw["joint"], target)
        and np.all(raw["bounds"] == limits)
        and not raw["mismatches"].any()
    )
    timers = np.stack((raw["wall"], raw["cpu"]), axis=-1) / 1e3
    typical, p95 = np.quantile(timers, [0.5, 0.95], axis=0)
    build = np.median(sql["build"], axis=0) / 1e3
    overhead = np.maximum(0, build[3:, None] - build[None, 1:3])
    saved = metrics["primary"][None, 1:3, 2] - metrics["primary"][3:, None, 2]
    price = overhead + typical[:, 1, 0, None]
    count = amortize(price, saved)
    passed = steady & metrics["passed"] & (count[:, 0] > 0) & (count[:, 0] <= 192)
    return {
        "median": typical,
        "p95": p95,
        "build": build,
        "saved": saved,
        "price": price,
        "count": count,
        "steady": np.asarray(steady),
        "passed": passed,
    }


def report():
    return {
        "run": 9218,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9210, 9213, 9214, 9215, 9217)],
        "arms": m.ARMS,
        "layout": "Timing quantiles in us. Each price includes second response table plus a nonnegative median build increment. Columns represent always ninth bundled, then previous targeted. Counts are scenario break-evens, -1 denotes nonpositive savings.",
    }, grade(
        m.read(9217),
        m.span.read(9210),
        m.cap.read(9213),
        m.cap.read(9214),
        m.cap.read(9215),
    )


if __name__ == "__main__":
    m.io.save(m.file(9218, "score"), *report())

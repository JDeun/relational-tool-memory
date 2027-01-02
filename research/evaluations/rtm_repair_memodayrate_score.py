"""R9029. Total wall time and GPU energy with actual setup and SQL charged."""

import numpy as np
import rtm_repair_memodayrate_data as data


def summarize(raw, pred, target):
    def panel(name):
        x = np.stack([a[name] for a in raw])
        if not np.isfinite(x).all() or np.any(x < 0):
            raise ValueError("Invalid measurement")
        return x

    def energy(key):
        a = panel(key)
        if a.dtype.kind != "i" or a.shape[-1] != 2 or np.any(a[..., 1] < a[..., 0]):
            raise ValueError("Bad energy pairs")
        return a[..., 1] - a[..., 0]

    if pred.shape != (2, 5, 4, 64, 4) or target.shape != (4, 64, 4):
        raise ValueError("Unexpected scoring inputs")
    hits = (pred == target).sum((2, 3, 4))
    if not np.all(hits):
        raise ValueError("No correct answers")
    ms = panel("setupMs") + panel("wallMs").sum(-1)
    if not np.all(ms):
        raise ValueError("Nonpositive duration")
    rate = 1000 * hits / ms
    peak = np.maximum(panel("setupPeak"), panel("peak").max(-1))
    unit = (energy("setupMJ") + energy("mJ").sum(-1)) / (1000 * hits)
    p95 = np.quantile(panel("latency"), 0.95, axis=(-2, -1), method="linear")
    flips = (pred != pred[:, 1:2]).sum((2, 3, 4))
    controls = [0, 2, 3]
    passed = (
        (rate[:, 1] >= 2 * rate[:, 4])
        & (hits[:, 1] + 4 >= hits[:, 4])
        & (unit[:, 1] <= unit[:, 4])
    )
    unique = (
        (hits[:, 1, None] >= hits[:, controls] + 8)
        & (rate[:, 1, None] > rate[:, controls])
    ).all(1)
    return {
        "hits": hits,
        "ms": ms,
        "peak": peak,
        "rate": rate,
        "unit": unit,
        "p95": p95,
        "flips": flips,
        "passed": passed,
        "unique": unique,
    }


def report():
    return {
        "run": 9029,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9024, 9026, 9027, 9028)],
        "arms": data.ARMS,
        "layout": "Hits, ms with setup and SQL, peak extra bytes, correct/s, GPU joules per correct, latency p95 ms, decisions changed from internal batch. Batching and unique gain criteria.",
    }, summarize(
        [data.read(k) for k in (9026, 9027)],
        data.read(9028)["pred"],
        data.labels(data.read(9024)["seeds"]),
    )


if __name__ == "__main__":
    data.io.save(data.file(9029, "score"), *report())

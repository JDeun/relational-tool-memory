"""R8505. Observe a diagnostic from a tool with persistent hidden reliability."""

import sqlite3

import numpy as np
from rtm_repair_memodayecho_extra import collect
from rtm_repair_memodaymix_filter import HELD, forecast


def replay(seed, streams, length):
    """Sample one tool process per quartet before looking at allocation."""
    rng = np.random.default_rng(seed + 2)
    groups = streams // 4
    start = rng.integers(2, size=groups)
    flips = rng.random((groups, length - 1)) < HELD[0]
    regime = np.column_stack((start, flips)).cumsum(axis=1) % 2
    risk = np.repeat(np.array(HELD[1:])[regime], 4, axis=0).ravel()
    return rng.random(streams * length) < risk


def evaluate(data, base):
    public = data.read(base)
    panel = data.panel(public)
    n = data.TEST[2]
    extra = collect(panel, public, *data.TEST, replay=replay)
    trust = {}
    for wrong in (False, True):
        p = panel if not wrong else {**panel, "previous": public["wrongPrevious"]}
        _, _, w, f = forecast(p, public["sku"], extra, n)
        # Truncate every stream at the same time without changing the layout.
        prefix = np.arange(len(w)) % n < n // 2
        _, _, wp, fp = forecast(
            {k: v[prefix] for k, v in p.items()},
            public["sku"][prefix],
            extra[:, prefix],
            n // 2,
        )
        np.testing.assert_allclose(w[prefix], wp, atol=1e-12, rtol=0)
        np.testing.assert_allclose(f[prefix], fp, atol=1e-12, rtol=0)
        trust["wrongTrust" if wrong else "trust"] = w
        trust["wrongFixed" if wrong else "fixed"] = f
    return {
        "run": base + 1,
        "registration": data.REG,
        "sources": [data.PINS[base]],
        "sqlite": sqlite3.sqlite_version,
        "layout": "One additional SQL receipt per quartet and time, unselected rows -1. Training-law adaptive and fixed fresh probabilities under the original and perturbed ledger. Zero on unqueried orders. No latent state or source labels.",
    }, {"extra": extra, **trust}


def report():
    import rtm_repair_memodaymix_data as data

    return evaluate(data, 8504)


if __name__ == "__main__":
    import rtm_repair_memodaymix_data as data

    data.io.save(data.file(8505, "extra"), *report())

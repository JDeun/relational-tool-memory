"""R7432. Freeze a four-and-four quota without reading returns."""

import numpy as np
import rtm_repair_apicheck_policy as prior

io, PINS = prior.io, prior.PINS
REG = "f457c135eaedbfef5e25effae22025b535a483ba"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-apibalance-{label}.json"


DEST = file(7432, "policy")


def schedule(d):
    lang = (d["event"] // 2) % 2
    if lang.shape != (16, 32) or not (lang.sum(1) == 16).all():
        raise ValueError("Unbalanced language pool")
    key = d["margin"]
    tie = np.broadcast_to(d["tie"], key.shape)
    parts = []
    counts = []
    for l in (0, 1):
        valid = lang == l
        order = np.lexsort((tie, np.where(valid, key, np.inf)), axis=-1)
        select = np.argsort(order, axis=-1) < 4
        if (select & ~valid).any():
            raise ValueError("Quota failure")
        parts.append(select)
        counts.append((d["low"] & valid).sum(-1))
    return {
        "selected": parts[0] | parts[1],
        "counts": np.stack(counts, -1),
        "language": lang,
    }


def report():
    return {
        "run": 7432,
        "registration": REG,
        "sources": [PINS[7429]],
        "layout": "Same requests and signs as R7429. Four checks per language. Counts record original global policy split by language, not the new quota.",
    }, schedule(io.load(prior.DEST, PINS[7429]))


if __name__ == "__main__":
    io.save(DEST, *report())

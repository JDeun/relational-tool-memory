"""R7141. New requests with the exact memory and coefficients from R7132."""

import numpy as np
import rtm_repair_tagbank_data as prior

io, PINS, MODELS, STATES = prior.io, prior.PINS, prior.MODELS, prior.STATES
REG = "e73ef5d7ca2e976d104841f133e761f0dad90be7"
SEEDS = (714101, 714102, 714103)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-followon-{label}.json"


DEST = file(7141, "data")


def continuation(earlier, values):
    from unicodedata import normalize

    import rtm_repair_farbank_tools as tools
    from rtm_repair_reliant_kernel import kernel

    if values.shape != (8, 16):
        raise ValueError("Expected eight new requests per slot")

    def key(x):
        return "".join(normalize("NFC", x).casefold().split())

    literals = [
        key(z)
        for g, row in enumerate(values)
        for x in row
        for z in (x, tools.execute(g, 0, x), tools.execute(g, 1, x))
    ]
    before = {
        key(x) for field in ("historyExample", "example") for x in earlier[field].flat
    }
    if len(set(literals)) != 384 or before.intersection(literals):
        raise ValueError("Duplicate follow-up literals")
    held = earlier["historyExample"][:, 0].reshape(8, 2, 2, 2)[:, :, 0, :].reshape(8, 4)
    d = prior.panel(np.hstack([held, values]), seeds=SEEDS, tools=tools)
    for name in (
        "history",
        "historyIndex",
        "historyExample",
        "receipt",
        "description",
        "tail",
        "context",
        "intro",
        "request",
    ):
        if not np.array_equal(d[name], earlier[name]):
            raise ValueError(f"Changed {name}")
    gram, cross = kernel(d["historyExample"], d["example"], d["index"][:, :2].copy())
    if not np.array_equal(gram, earlier["gram"]):
        raise ValueError("Changed historical kernel")
    return dict(
        d, gram=gram, cross=cross, beta=earlier["beta"], general=earlier["general"]
    )


def report():
    import rtm_repair_freshtrust_data as source
    from rtm_repair_followon_inputs import bank

    old = io.load(source.DEST, PINS[7132])
    return {
        "run": 7141,
        "registration": REG,
        "sources": [PINS[7132]],
        "seeds": SEEDS,
        "layout": "R7132 histories and beta, sixteen disjoint follow-up requests per operation pair. History, visible prompt fields and the two possible outcomes predate interventions.",
    }, continuation(old, bank())


if __name__ == "__main__":
    io.save(DEST, *report())

"""R7285. New operation pairs for query-dependent value transport."""

import rtm_repair_latepair_data as previous

io, PINS, MODELS, STATES = previous.io, previous.PINS, previous.MODELS, previous.STATES
REG = "b5e70f288674f856e0c86bf4cf236df3f2bc414c"
SEEDS = (728501, 728502, 728503)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-queryfit-{label}.json"


DEST = file(7285, "data")


def challenge(old):
    import rtm_repair_queryfit_tools as tools

    return previous.challenge(old, tools=tools, seeds=SEEDS)


def report():
    import rtm_repair_reweigh_data as parent

    old = io.load(parent.DEST, PINS[7270])
    return {
        "run": 7285,
        "registration": REG,
        "sources": [PINS[7270]],
        "seeds": SEEDS,
        "layout": "Eight new operation pairs in English and Korean. Same structural kernel and fitted coefficients as R7270. Two past inputs per slot, 128 requests.",
    }, challenge(old)


if __name__ == "__main__":
    io.save(DEST, *report())

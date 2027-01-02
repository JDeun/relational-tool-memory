"""R7270. New operation pairs for selective per-input retention."""

import rtm_repair_latepair_data as previous

io, PINS, MODELS, STATES = previous.io, previous.PINS, previous.MODELS, previous.STATES
REG = "84b3f05b06367a0b86c2be7de621489d2322e53e"
SEEDS = (727001, 727002, 727003)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-reweigh-{label}.json"


DEST = file(7270, "data")


def challenge(old):
    import rtm_repair_reweigh_tools as tools

    return previous.challenge(old, tools=tools, seeds=SEEDS)


def report():
    import rtm_repair_valuelate_data as parent

    old = io.load(parent.DEST, PINS[7225])
    return {
        "run": 7270,
        "registration": REG,
        "sources": [PINS[7225]],
        "seeds": SEEDS,
        "layout": "Eight new operation pairs in English and Korean. Same structural kernel and fitted coefficients as R7225. Two past inputs per slot, 128 requests.",
    }, challenge(old)


if __name__ == "__main__":
    io.save(DEST, *report())

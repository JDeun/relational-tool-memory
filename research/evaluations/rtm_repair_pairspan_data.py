"""R7312. New operation pairs for paired input and output span reads."""

import rtm_repair_latepair_data as previous

io, PINS, MODELS, STATES = previous.io, previous.PINS, previous.MODELS, previous.STATES
REG = "007cbca951240336bac6469ed5821c03aff9c47c"
SEEDS = (731201, 731202, 731203)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-pairspan-{label}.json"


DEST = file(7312, "data")


def challenge(old):
    import rtm_repair_pairspan_tools as tools

    return previous.challenge(old, tools=tools, seeds=SEEDS)


def report():
    import rtm_repair_grounded_data as parent

    old = io.load(parent.DEST, PINS[7300])
    return {
        "run": 7312,
        "registration": REG,
        "sources": [PINS[7300]],
        "seeds": SEEDS,
        "layout": "Eight new operation pairs in English and Korean. Same structural kernel and fitted coefficients as R7300. Two past inputs per slot, 128 requests.",
    }, challenge(old)


if __name__ == "__main__":
    io.save(DEST, *report())

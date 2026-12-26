"""R7225. New requests and archive with the previous generation procedure."""

import rtm_repair_latepair_data as previous

io, PINS, MODELS, STATES = previous.io, previous.PINS, previous.MODELS, previous.STATES
REG = "6797840074bc5b864e5d6d7e8ac4f485494ced68"
SEEDS = (722501, 722502, 722503)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-valuelate-{label}.json"


DEST = file(7225, "data")


def challenge(old):
    import rtm_repair_valuelate_tools as tools

    return previous.challenge(old, tools=tools, seeds=SEEDS)


def report():
    import rtm_repair_repeatlate_data as parent

    old = io.load(parent.DEST, PINS[7201])
    return {
        "run": 7225,
        "registration": REG,
        "sources": [PINS[7201]],
        "seeds": SEEDS,
        "layout": "Eight held-out operations in two languages, sixteen archive slots, two historical inputs per slot, 128 new requests. Same kernel, fitted coefficients and bypass prompts as R7201.",
    }, challenge(old)


if __name__ == "__main__":
    io.save(DEST, *report())

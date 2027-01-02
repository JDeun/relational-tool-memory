"""R7201. New requests and archive with the previous generation procedure."""

import rtm_repair_latepair_data as previous

io, PINS, MODELS, STATES = previous.io, previous.PINS, previous.MODELS, previous.STATES
REG = "48649a07e978ae5cf6cde1270a5bcc6e7b57da37"
SEEDS = (720101, 720102, 720103)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-repeatlate-{label}.json"


DEST = file(7201, "data")


def challenge(old):
    import rtm_repair_repeatlate_tools as tools

    return previous.challenge(old, tools=tools, seeds=SEEDS)


def report():
    old = io.load(previous.DEST, PINS[7186])
    return {
        "run": 7201,
        "registration": REG,
        "sources": [PINS[7186]],
        "seeds": SEEDS,
        "layout": "Eight held-out operations in two languages, sixteen archive slots, two historical inputs per slot, 128 new requests. Same kernel, fitted coefficients and bypass prompts as R7186.",
    }, challenge(old)


if __name__ == "__main__":
    io.save(DEST, *report())

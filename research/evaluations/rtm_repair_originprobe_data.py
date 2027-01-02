"""R7324. New operation pairs for paired native answer correction."""

import rtm_repair_latepair_data as previous

io, PINS, MODELS, STATES = previous.io, previous.PINS, previous.MODELS, previous.STATES
REG = "0ce5857b0516b149537d4ed66b5172d71627ece7"
SEEDS = (732401, 732402, 732403)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-originprobe-{label}.json"


DEST = file(7324, "data")


def challenge(old):
    import rtm_repair_originprobe_tools as tools

    return previous.challenge(old, tools=tools, seeds=SEEDS)


def report():
    import rtm_repair_pairspan_data as parent

    old = io.load(parent.DEST, PINS[7312])
    return {
        "run": 7324,
        "registration": REG,
        "sources": [PINS[7312]],
        "seeds": SEEDS,
        "layout": "Eight new operation pairs in English and Korean. Same structural kernel and fitted coefficients as R7312. Two past inputs per slot, 128 requests.",
    }, challenge(old)


if __name__ == "__main__":
    io.save(DEST, *report())

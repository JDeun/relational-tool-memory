"""R7252. Development replay with the same held-out library calls as R7225."""

import rtm_repair_valuelate_data as source

io, PINS, MODELS = source.io, source.PINS, source.MODELS
REG = "a91985958af6a90ef81a09dbff480c8a5db4db6e"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-queryshift-{label}.json"


DEST = file(7252, "data")


def report():
    data = io.load(source.DEST, PINS[7225])
    return {
        "run": 7252,
        "registration": REG,
        "sources": [PINS[7225]],
        "layout": "Development reuse of R7225 without changing archive signs, query order, frozen relation coefficients or ordinary prompts.",
    }, data


if __name__ == "__main__":
    io.save(DEST, *report())

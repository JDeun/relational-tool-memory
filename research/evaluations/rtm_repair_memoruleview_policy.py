"""R8236. Read the learned attention scores without the downstream writing path."""

import rtm_repair_memomentor_data as p
from rtm_repair_memoruleview_read import read

io, PINS = p.io, p.PINS
REG = "4d7697acbbbd5b90b46288d79c1d89af61e0771c"
ARMS = tuple(
    name + mode
    for name in ("slot", "prior", "external", "noQuery", "noHistory", "noCheck")
    for mode in ("Max", "Soft")
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoruleview-{label}.json"


DEST = file(8236, "policy")


def report():
    h = io.load(p.file(8233, "policy"), PINS[8233])
    m = read(h["scores"], h["states"])
    return {
        "run": 8236,
        "registration": REG,
        "sources": [PINS[8233]],
        "arms": ARMS,
        "layout": "Each row reads only its own pre-write query scores. Both possible replies. No response selection.",
    }, {"margins": m, "actions": m > 0}


if __name__ == "__main__":
    io.save(DEST, *report())

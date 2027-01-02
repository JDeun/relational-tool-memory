"""R7210. Reuse the original stopping rule on fresh histories."""

import rtm_repair_repeattrust_policy as src
from rtm_repair_stopaudit_policy import PRICE, choose

old, io, PINS, REG = src.old, src.io, src.PINS, src.REG


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-repeatstop-{label}.json"


DEST = file(7210, "policy")


def report():
    f = io.load(src.DEST, PINS[7207])
    estimate = io.load(old.cal.DEST, PINS[7159])["estimate"][1]
    return {
        "run": 7210,
        "registration": REG,
        "sources": [PINS[n] for n in (7159, 7207)],
        "prices": PRICE.tolist(),
        "layout": "Target inspections and final receipt per calibration count, orientation, initial input, first and second error, price and slot. The same 32 trusted calibration observations precede the target decision.",
    }, choose(f["q"], estimate, f["matches"], f["state"])


if __name__ == "__main__":
    io.save(DEST, *report())

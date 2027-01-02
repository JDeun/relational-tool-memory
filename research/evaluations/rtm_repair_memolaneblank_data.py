"""R8035. Keep the receipt and request, replace only the lane and amount in the example."""

import numpy as np
import rtm_repair_memolane_data as source

io, PINS, MODELS, ARMS = source.io, source.PINS, source.MODELS, source.ARMS
REG = "caefb89f5e9bdd237a91f734f4bae6695f6162b3"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memolaneblank-{label}.json"


DEST = file(8035, "data")


def modify(s):
    intro, example, question = s.split("\n", 2)
    if intro or example.count('"amber"') != 1 or example.count('"value":1}}}') != 1:
        raise ValueError("Expected a single literal example")
    return (
        "\n"
        + example.replace('"amber"', '"<lane>"').replace(
            '"value":1}}}', '"value":<amount>}}}'
        )
        + "\n"
        + question
    )


def report():
    d = io.load(source.DEST, PINS[8023])
    text = np.array([[modify(str(s)) for s in row] for row in d["right"]])
    return {
        "run": 8035,
        "registration": REG,
        "sources": [PINS[8023]],
        "layout": "R8023 with both concrete demonstration values replaced by placeholders. All receipts, questions and opening JSON prefixes stay identical.",
    }, {**d, "right": text}


if __name__ == "__main__":
    io.save(DEST, *report())

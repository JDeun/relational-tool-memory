"""R9383. Decision margins at fixed report pairs before applying historical choices."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayconfidencelog_fit as log
import rtm_repair_memodayconfidencepair_data as pair
from rtm_prefix_locks import PINS

REG = "154c45908bcd443504fcdea7401edcd14facf613"
NAMES = ["data", "score", "verify"]


def file(n, label):
    if n not in range(9383, 9386) or label != NAMES[n - 9383]:
        raise ValueError("Invalid memodaytrustlimit stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaytrustlimit-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9383]), PINS[n])


def report():
    scores = pair.read(9368)["scores"]
    internal, direct = scores[:, 0], scores[:, 8]
    delta = internal - direct
    protected = np.abs(direct) > np.abs(delta)
    flip = (internal > 0) != (direct > 0)
    if (protected & flip).any():
        raise ValueError("Protected decision changed")
    sources = [PINS[n] for n in (9361, 9363, 9365, 9368)]
    if log.read(9363)["level"].shape != (128, 6, 5, 32):
        raise ValueError("Invalid historical panel")
    return {
        "run": 9383,
        "registration": REG,
        "sources": sources,
        "layout": "Qwen and Gemma by chosen source, trust, context, item. Product minus softHz. Strict direct margin test and observed decision changes.",
    }, {"delta": delta, "protected": protected, "flip": flip}


if __name__ == "__main__":
    io.save(file(9383, "data"), *report())

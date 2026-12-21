"""R6721. Collect past service outputs through the public Python functions."""

import platform

import numpy as np
import rtm_prefix_locks
import rtm_regex_alert as io
import rtm_repair_switchboard_receipt as receipt
import rtm_repair_switchboard_world as world

PINS = rtm_prefix_locks.PINS

REG = "bcaab82b2f96d2861bbe13cda12183b9c11d59e8"
SEED = 672101


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-switchboard-{label}.json"


DEST = file(6721, "data")


def report():
    w = world.generate(SEED)
    book = receipt.vocabulary()
    seen, past = receipt.previous(w, book)
    np.testing.assert_array_equal(seen, w["source"])
    return {
        "run": 6721,
        "registration": REG,
        "sources": [],
        "seed": SEED,
        "python": platform.python_version(),
        "families": receipt.tools.FAMILIES,
        "scenarios": world.NAMES,
        "calls": {"reference": 384, "past": int(seen.size)},
        "layout": "Family, path, time, service-major setting. Route prepends a scenario. Only seen (four decoded past responses) goes to the learner. Variant and unseen link plan are private to the environment.",
    }, {**w, "book": book, "seen": seen, "pastRaw": past}


if __name__ == "__main__":
    io.save(DEST, *report())

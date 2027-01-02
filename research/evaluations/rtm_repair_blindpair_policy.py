"""R7156. Apply the unmodified R7144 decision rules to eight unseen pairs."""

import rtm_repair_blindpair_data as src
import rtm_repair_followon_policy as frozen

io, PINS, base = src.io, src.PINS, frozen.base
DEST = src.file(7156, "policy")
METHODS, DIRECT, EXTERNAL = frozen.METHODS, frozen.DIRECT, frozen.EXTERNAL


def report():
    return {
        "run": 7156,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7153, 7154, 7155)],
        "methods": METHODS,
        "direct": DIRECT,
        "afterEarly": EXTERNAL,
        "damaged": base.DAMAGED,
        "layout": "R7144 choices and state-conditioned votes. The first 47 use the original methods, followed by residual writes, two ablations and four external rescales. No parameter refit.",
    }, frozen.predict(src, 7153)


if __name__ == "__main__":
    io.save(DEST, *report())

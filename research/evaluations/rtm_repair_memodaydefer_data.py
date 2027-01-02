"""R8719. Shuffle the status transition independently from the policy and targets."""

import rtm_repair_memodaycoflip_data as evidence
import rtm_repair_memodayfocus_data as prior

REG = "50edf0117973a83cc4ade3ceed398b336ccce675"
io, PINS, MODELS, NAMES = prior.io, prior.PINS, prior.MODELS, prior.NAMES
ARMS = ("deferred", "eager", "hidden", "text")
COLUMNS = (0, 0, 7, 6)
WORLD = 2


def file(n, label):
    if n not in range(8719, 8726) or NAMES[n - 8719] != label:
        raise ValueError("Unknown deferred-read test")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaydefer-{label}.json"


def read(n):
    if n not in range(8719, 8726):
        raise ValueError("Unknown deferred read")
    return io.load(file(n, NAMES[n - 8719]), PINS[n])


def report():
    from rtm_repair_memodaydefer_design import design

    old = prior.read(8702)
    checked = evidence.read(8714)["observed"][0, WORLD]
    return {
        "run": 8719,
        "registration": REG,
        "sources": [PINS[8702], PINS[8714]],
        "seeds": [871901, 871902],
        "layout": "Order changes and cache probe slots. No dates from the evaluation. Account sampling uses only check availability.",
    }, {
        **{k: old[k] for k in ("train", "test", "trainSwap")},
        **design(checked, old["swap"]),
    }


if __name__ == "__main__":
    io.save(file(8719, "data"), *report())

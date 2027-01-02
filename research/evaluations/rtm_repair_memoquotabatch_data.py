"""R8062. Regroup only north quantity batches using observable inputs."""

import rtm_repair_memoquotanear_data as base

io, PINS, MODELS, ARMS, public, SEED = (
    base.io,
    base.PINS,
    base.MODELS,
    base.ARMS,
    base.public,
    base.SEED,
)
REG = "596a8499c34320dab92c16b98d91fe18b382ce50"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoquotabatch-{label}.json"


DEST = file(8062, "data")


def report():
    from rtm_repair_memoquotabatch_schedule import regroup

    d = io.load(base.DEST, PINS[8056])
    observed = public(d)
    train = {
        k: observed[k][:64]
        for k in ("transport", "preferred", "keys", "steps", "task", "site")
    }
    steps = regroup(train)
    return {
        "run": 8062,
        "registration": REG,
        "sources": [PINS[8056]],
        "layout": "Regroup the 64 north rows of each quantity epoch by first occurrence. Two duplicate pairs plus four singleton observations per batch. Lane steps and weights unchanged.",
    }, {**d, "steps": steps}


if __name__ == "__main__":
    io.save(DEST, *report())

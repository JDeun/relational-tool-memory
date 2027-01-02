"""R7072. New held-out examples, keeping all support and calibration records fixed."""

import rtm_repair_iodelta_data as prev

io, PINS, MODELS = prev.io, prev.PINS, prev.MODELS
REG = "0995dc0c2564f87fddb95023536c80635de2c143"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-axisprobe-{label}.json"


DEST = file(7072, "data")


def report():
    import rtm_repair_axisprobe_holdout as held
    import rtm_repair_iodelta_bank as bank
    import rtm_repair_iodelta_holdout as past

    old = io.load(prev.DEST, PINS[7066])
    transfer = io.load(prev.prior.DEST, PINS[7057])
    prev.disjoint(transfer, bank.SUPPORT, bank.CALIBRATION, past.INPUTS, held.INPUTS)
    index, prompt, example = prev.panel(held.INPUTS, held.TEMPLATES, 707223)
    return {
        "run": 7072,
        "registration": REG,
        "sources": [PINS[7057], PINS[7066]],
        "layout": "R7066 support and calibration unchanged. New matched test inputs and wording shuffled with seed 707223.",
    }, dict(old, index=index, prompt=prompt, example=example)


if __name__ == "__main__":
    io.save(DEST, *report())

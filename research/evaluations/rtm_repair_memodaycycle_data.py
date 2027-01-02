"""R8695. Eight paired traversals with an exact-text revision at pass five."""

import rtm_repair_memodayfresh_data as prior
from rtm_repair_memodaycycle_design import design

REG = "e29ed9ddf4f5c3470b99404c41784410a972ec80"
io, PINS, MODELS, NAMES = prior.io, prior.PINS, prior.MODELS, prior.NAMES
ARMS = ("write", "scores", "roleHidden001", "roleText1")
COLUMNS = (0, 12, 16, 13)


def file(n, label):
    if n not in range(8695, 8702) or NAMES[n - 8695] != label:
        raise ValueError("Unknown policy cycle")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaycycle-{label}.json"


def read(n):
    if n not in range(8695, 8702):
        raise ValueError("Unknown cycle")
    return io.load(file(n, NAMES[n - 8695]), PINS[n])


def report():
    x = prior.read(8688)
    inputs = {k: x[k] for k in ("train", "test", "trainSwap")}
    return {
        "run": 8695,
        "registration": REG,
        "sources": [PINS[8681], PINS[8688]],
        "layout": "Raw notices and order schedule. A policy slot survives changes of account. Replace the text in every slot halfway.",
    }, {**inputs, **design(prior.prior.read(8681)["swap"])}


if __name__ == "__main__":
    io.save(file(8695, "data"), *report())

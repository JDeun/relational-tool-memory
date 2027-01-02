"""R8080. Match every public request and audit but change response availability."""

import numpy as np
import rtm_repair_memoquotaaudit_policy as prior
from rtm_repair_memoquotanow_filter import infer

io, PINS, ARMS, READERS, base = (
    prior.io,
    prior.PINS,
    prior.ARMS,
    prior.READERS,
    prior.base,
)
REG = "0537d6aaae3feee30b0c7531cb263703a82d80d0"
SEED = 808001


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoquotanow-{label}.json"


DEST = file(8080, "policy")


def decide(table, public, audit):
    delayed = prior.decide(table, public, audit)
    now = infer(audit)
    now["actions"] = prior.choose(table, public, now["choices"])
    for key in now:
        np.testing.assert_array_equal(now[key][:, -1], delayed[key][:, -1])
    np.testing.assert_array_equal(
        now["actions"][..., :2, :, :], delayed["actions"][..., :2, :, :]
    )
    return {**delayed, **{"now_" + k: v for k, v in now.items()}}


def report():
    d = io.load(base.DEST, PINS[8062])
    y = io.load(base.file(8065, "policy"), PINS[8065])
    data = prior.build(SEED)
    return {
        "run": 8080,
        "registration": REG,
        "sources": [PINS[8062], PINS[8065]],
        "seed": SEED,
        "arms": ARMS,
        "readers": READERS,
        "layout": "R8077 actions and now_ actions with receipts available before the decision. Same 15 audits per stream. Last block has no new audit.",
    }, decide(prior.catalogue(d, y), data["public"], data["audit"])


if __name__ == "__main__":
    io.save(DEST, *report())

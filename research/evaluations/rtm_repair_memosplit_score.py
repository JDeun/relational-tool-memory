"""R8219. Reveal one local outcome only after locking all four policies."""

import numpy as np
import rtm_repair_memosplit_data as p
from rtm_repair_memobudgetask_policy import DEST as SECOND
from rtm_repair_memodispute_score import outcomes, response, submit
from rtm_repair_memofreshaudit_policy import DEST as FOURTH
from rtm_repair_memosplit_metrics import interference, metrics
from rtm_repair_memotutor_policy import DEST as THIRD

io, PINS = p.io, p.PINS
LOCK = "LOCK8218"
FOURTH_LOCK = "CHECK8227"
THIRD_LOCK = "CHECK8224"
SECOND_LOCK = "CHECK8221"
COMMIT = "COMMIT8218"
DEST = p.file(8219, "score")


def report():
    if (
        PINS.get(8218) != LOCK
        or PINS.get(8221) != SECOND_LOCK
        or PINS.get(8224) != THIRD_LOCK
        or PINS.get(8227) != FOURTH_LOCK
    ):
        raise ValueError("All policies must be frozen")
    h = io.load(p.file(8218, "policy"), LOCK)
    io.load(SECOND, SECOND_LOCK)
    io.load(THIRD, THIRD_LOCK)
    io.load(FOURTH, FOURTH_LOCK)
    d = io.load(p.DEST, PINS[8215])
    source = io.load(p.old.old.DEST, PINS[8167])
    reply, keep, kind, group = response(d, h, source, submit, seed=p.SEED)
    a = outcomes(h["actions"], reply)
    target = p.old.old.answers(d["bits"][128:], kind)
    np.testing.assert_array_equal(
        target[None].repeat(2, axis=0)[~keep].reshape(2, 128), reply
    )
    z = metrics(a, target, keep, group, h["restored"], h["general"])
    active = interference(h["top"], h["kl"])
    return {
        "run": 8219,
        "registration": p.REG,
        "sources": [PINS[8167], PINS[8215], LOCK, SECOND_LOCK, THIRD_LOCK, FOURTH_LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Seven unqueried states per sentence. Irrelevant active memory is evaluated separately on 120 unrelated prompts.",
    }, dict(
        reply=reply, keep=keep, kind=kind, group=group, target=target, **z, **active
    )


if __name__ == "__main__":
    io.save(DEST, *report())

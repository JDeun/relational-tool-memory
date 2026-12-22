"""R8207. Score compatible nearest writes on the seven unseen outcomes."""

import numpy as np
import rtm_repair_memoagreecheck_data as p
from rtm_repair_memoagreecheck_metrics import metrics
from rtm_repair_memobitloss_policy import DEST as THIRD
from rtm_repair_memodispute_score import outcomes, response, submit
from rtm_repair_memogapcheck_policy import DEST as SECOND

io, PINS = p.io, p.PINS
LOCK = "201d493452d84e0805d2e478a8492834720b9cc8e3057b4821e940a6b37277c2"
SECOND_LOCK = "dc80637da8ce76a446bb52e32733858f242d6409663c65c865c40fc718a8b300"
THIRD_LOCK = "fd7fbd5ff3139b34f3189ac5bf3ea4afa6553ef3d275eab72c78d50a4f5111f6"
COMMIT = "3880643431f6382f49b3a4ed0ef7f42d6dce7677"
DEST = p.file(8207, "score")


def report():
    if (
        PINS.get(8206) != LOCK
        or PINS.get(8209) != SECOND_LOCK
        or PINS.get(8212) != THIRD_LOCK
    ):
        raise ValueError("All three policies must be frozen")
    h = io.load(p.file(8206, "policy"), LOCK)
    io.load(SECOND, SECOND_LOCK)
    io.load(THIRD, THIRD_LOCK)
    d = io.load(p.DEST, PINS[8203])
    source = io.load(p.old.old.DEST, PINS[8167])
    reply, keep, kind, group = response(d, h, source, submit, seed=p.SEED)
    a = outcomes(h["actions"], reply)
    target = p.old.old.answers(d["bits"][128:], kind)
    np.testing.assert_array_equal(
        target[None].repeat(2, axis=0)[~keep].reshape(2, 128), reply
    )
    z = metrics(a, target, keep, group, h["restored"], h["general"])
    return {
        "run": 8207,
        "registration": p.REG,
        "sources": [PINS[8167], PINS[8203], LOCK, SECOND_LOCK, THIRD_LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Compare against both the average over compatible examples and the nearest unverified example. Mask the confirmation before all grading.",
    }, dict(reply=reply, keep=keep, kind=kind, group=group, target=target, **z)


if __name__ == "__main__":
    io.save(DEST, *report())

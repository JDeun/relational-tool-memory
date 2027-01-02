"""R8158. Link frozen service choices to the observed next situation."""

import numpy as np
import rtm_repair_memointentpair_data as source
import rtm_repair_memolinkchallenge_policy as previous

io, PINS = source.io, source.PINS
REG = "cdcfd6a27bd13bff56dab327f18d430a77b31d5c"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memolinkuse-{label}.json"


DEST = file(8158, "policy")


def assemble(c, nxt):
    if nxt.shape != (len(c["current"]),) or not np.isin(nxt, (1, 2, 3)).all():
        raise ValueError("Unexpected next observation")
    later = np.take_along_axis(c["future"], (nxt - 1)[:, None, None], axis=2)[..., 0]
    return np.stack((c["current"], later), axis=-1)


def report():
    y = io.load(source.file(8146, "policy"), PINS[8146])
    c = io.load(previous.DEST, PINS[8155])
    nxt = previous.old.future(previous.SEED)
    return {
        "run": 8158,
        "registration": REG,
        "sources": [PINS[8146], PINS[8155]],
        "policies": previous.POLICIES,
        "layout": "Frozen action table and estimated states at the initial and the next observed situation. No labels or model updates.",
    }, {
        "amount": y["amount"],
        "state": assemble(c, nxt),
        "novel": c["novel"],
        "nextState": nxt,
    }


if __name__ == "__main__":
    io.save(DEST, *report())

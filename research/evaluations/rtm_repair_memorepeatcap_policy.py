"""R7533. Restrict the audit to joint reader outputs and observed-state actions."""

import numpy as np
import rtm_repair_memorepeat_policy as prior

io, PINS = prior.io, prior.PINS
REG = "ae74f72d64171d74b436065486856f19a0c1b959"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memorepeatcap-{label}.json"


DEST = file(7533, "policy")


def policy(old):
    v = old["votes"]
    if (
        v.shape != (3, 32, 8, 2, 2, 3)
        or v.dtype.kind != "i"
        or not np.isin(v, (-1, 0, 1)).all()
        or not np.array_equal(old["rates"], prior.RATES)
        or not np.array_equal(old["pick"], prior.choices(old["strength"]))
    ):
        raise ValueError("Changed table or selectors")
    return {"votes": v[..., 0], "pick": old["pick"], "rates": old["rates"]}


def report():
    return {
        "run": 7533,
        "registration": REG,
        "sources": [PINS[7530]],
        "layout": "Only the joint vote for each observed pair and the earlier actions. No true world or realized error available to the selector.",
    }, policy(io.load(prior.DEST, PINS[7530]))


if __name__ == "__main__":
    io.save(DEST, *report())

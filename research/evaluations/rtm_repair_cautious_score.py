"""R6780. Grade held action and literal requests, including every exchange."""

import numpy as np
import rtm_repair_allswap_score as swap
import rtm_repair_cautious_freeze as freeze
import rtm_repair_gatehold_score as previous

src, io, PINS, REG = freeze.data, freeze.io, freeze.PINS, freeze.REG
DEST = src.file(6780, "score")


def report():
    meta, rows = previous.grade(src, freeze.policy, 6773)
    w = io.load(src.DEST, PINS[6773])
    policy = io.load(freeze.policy.DEST, PINS[6776])
    comparator = policy["prior48"][:, w["heldIndex"]]
    rows["correct48"] = ((comparator > 0) == np.array([True, False])).sum(-2)
    frozen = io.load(freeze.DEST, PINS[6779])
    edge = previous.old.targets(io.load(previous.old.data.DEST, PINS[6672]))[0]
    rows["table"] = np.stack(
        [
            swap.table(sign, active, edge)
            for sign, active in zip(frozen["sign"], frozen["active"], strict=True)
        ]
    )
    meta["layout"] += (
        " Correct48 is standalone prior training accuracy on the held instructions by model, language and role. Exchange table follows R6751, including diagonal, in current gate order."
    )
    return meta, rows


if __name__ == "__main__":
    io.save(DEST, *report())

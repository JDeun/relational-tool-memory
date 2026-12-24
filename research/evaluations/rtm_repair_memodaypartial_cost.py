"""R9656. Matched prefix costs for the partial-replication timing sample."""

import numpy as np
import rtm_repair_memodaypartial_data as m
from rtm_repair_memodaycausesplit_cost import DIRECT, compare
from rtm_repair_memodayearlygate_cost import targets


def report():
    answers = targets(m.read(9648)["index"], m.read(9649)["truth"][0])
    policy, seal, gates = map(m.read, (9650, 9653, 9655))
    rows = [
        compare(
            m.read(9651 + i),
            policy,
            seal["scores"][i],
            answers,
            gates["hooks"][i],
            gates["superior"][i],
        )
        for i in range(2)
    ]
    return m.meta(
        9656,
        [9648, 9649, 9650, 9651, 9652, 9653, 9655],
        "Same eight reads, first half-replicated stale history. Matched timing starts with tokens and rule decisions ready. Wall, CPU and batch percentiles in ms. Incremental and total CUDA bytes. Ten percent hit-rate advantage and no extra peak required.",
        arms=[m.ARMS[i] for i in m.TIMED],
        comparators=DIRECT,
        seed=963401,
    ), {k: np.stack([row[k] for row in rows]) for k in rows[0]}


if __name__ == "__main__":
    m.io.save(m.file(9656, "cost"), *report())

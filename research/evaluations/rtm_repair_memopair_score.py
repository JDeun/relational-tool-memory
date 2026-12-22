"""R8276. Only the scorer obtains the current and archival confirmations."""

import numpy as np
import rtm_repair_memopair_policy as policy
from rtm_repair_memopair_metrics import results, select
from rtm_repair_memopair_observe import historical, present
from rtm_repair_memopair_policy import PINS, io, p
from rtm_repair_memosplit_metrics import interference

LOCK = "CHECK8275"
COMMIT = "LOCKHEAD"
DEST = p.file(8276, "score")


def report():
    import rtm_repair_memopairall_policy as allpairs
    import rtm_repair_memopairroute_policy as replica
    import rtm_repair_memopairtop_policy as toptwo

    for n, path, digest in [
        (8275, policy.DEST, LOCK),
        (8278, replica.DEST, "CHECK8278"),
        (8281, allpairs.DEST, "CHECK8281"),
        (8284, toptwo.DEST, "CHECK8284"),
    ]:
        if digest != PINS.get(n):
            raise ValueError("Missing freeze")
        io.load(path, digest)
    h = io.load(policy.DEST, LOCK)
    source = io.load(p.old.old.DEST, PINS[8167])
    d = io.load(p.DEST, PINS[8272])
    rows, pair = p.pairs(source)
    kind, group = source["kind"][rows], source["group"][rows]
    np.testing.assert_array_equal(d["bits"][128:], p.simulation(pair)[0])
    reply, keep = present(source, d, h["choice"])
    repReply, repKeep = present(source, d, h["repChoice"])
    observed = historical(source, h["index"], h["pastChoice"])
    target = p.old.old.answers(d["bits"][128:], kind)
    z = results(select(h, reply, observed), target, keep, group, h)
    z.update(interference(h["top"], h["kl"]))
    z.update(
        reply=reply,
        keep=keep,
        repReply=repReply,
        repKeep=repKeep,
        observed=observed,
        target=target,
        kind=kind,
        group=group,
    )
    return {
        "run": 8276,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8167, 8254, 8272, 8275, 8278, 8281, 8284)],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "22 current readers, past slot, routed slot, 11 historical and 11 routed direct. Intervals ordered as in advantage().",
    }, z


if __name__ == "__main__":
    io.save(DEST, *report())

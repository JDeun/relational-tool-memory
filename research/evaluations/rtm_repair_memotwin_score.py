"""R8336. Select a branch only after the local validators have responded."""

import numpy as np
import rtm_repair_memotwin_policy as h
from rtm_repair_memotwin_observe import observe

p, io, PINS = h.p, h.io, h.PINS
DEST = p.file(8336, "score")
LOCK = "CHECK8335"
COMMIT = "LOCKHEAD"


def evaluate(a, b, truth):
    i = np.arange(128)
    one = a["one"][:, i, b["reply"]]
    blind = a["blind"][:, i, b["reply"]]
    two = a["two"][:, i, b["reply"], b["second"]]
    rule = a["treeresolved"][i, b["reply"], b["second"]]
    direct = h.table()[rule[:, None], a["states"]]
    eq = np.testing.assert_array_equal
    eq(direct, truth)

    def wins(y, keep):
        return ((y == truth) | ~keep).all(axis=-1)

    all_states = np.ones((128, 8), bool)
    opened = ~b["remain"]
    success = np.stack(
        [
            wins(a["without"], all_states),
            wins(blind, b["keep"]),
            wins(one, b["keep"]),
            wins(two, b["remain"]),
            wins(two, all_states),
            wins(two, opened),
        ],
        axis=-1,
    )
    counts = success.sum(1)
    if (counts[:, 1] > 64).any():
        raise ValueError("Exceeded the one-bit neutral bound")
    return {
        "rule": rule,
        "success": success,
        "counts": counts,
        "passed": (counts[:, 3] >= 126) & a["restored"] & (a["general"] == 0),
    }


def report():
    import rtm_repair_memotwinaudit_policy as audit
    import rtm_repair_memotwinextra_policy as extra
    import rtm_repair_memotwinignore_policy as ignore
    import rtm_repair_memotwintext_policy as text

    for n, path, digest in (
        (8335, h.DEST, LOCK),
        (8338, text.DEST, "CHECK8338"),
        (8341, ignore.DEST, "CHECK8341"),
        (8344, extra.DEST, "CHECK8344"),
        (8347, audit.DEST, "CHECK8347"),
    ):
        if PINS[n] != digest:
            raise ValueError("Unfrozen reader")
        io.load(path, digest)
    a = io.load(h.DEST, LOCK)
    v = io.load(p.DEST, PINS[8332])
    source = io.load(p.p.old.old.DEST, PINS[8167])
    rows = p.order()
    b = observe(source, v, rows, a["treechoice"], a["treefollow"])
    kind = source["kind"][rows]
    group = source["group"][rows]
    truth = p.p.old.old.answers(v["bits"][128:], kind)
    perf = evaluate(a, b, truth)
    h.eq(perf["rule"], kind ^ 1)
    near = perf["rule"] == a["treenear"]
    h.eq(np.bincount(group[near]), 2)
    return {
        "run": 8336,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8167, 8332, 8335, 8338, 8341, 8344, 8347)],
        "commit": COMMIT,
        "freeze": LOCK,
        "axes": [
            "textZeroAll",
            "neutralOneSeven",
            "textOneSeven",
            "textTwoSix",
            "textTwoAll",
            "textTwoChecked",
        ],
        "layout": "Only selected second question is submitted. Zero uses all rows. One and two use seven and six unqueried states.",
    }, {**b, **perf, "group": group, "target": truth, "near": near}


if __name__ == "__main__":
    io.save(DEST, *report())

"""R8354. Only open the first answer and its follow-up after the freezes."""

import numpy as np
import rtm_repair_memostill_policy as h
from rtm_repair_memopair_observe import ask
from rtm_repair_memostill_metrics import main

p, io, PINS = h.p, h.io, h.PINS
DEST = p.file(8354, "score")
LOCK = "CHECK8353"
COMMIT = "LOCKHEAD"


def observe(s, v, a, caller=ask):
    # Map only the scorer's randomized request IDs to the recorded local
    # validator transport and lane for this language, wording family and rule.
    group, kind = divmod(p.order(), 8)
    index = np.arange(128, 256)
    lookup = np.full((16, 8), -1, dtype=int)
    lookup[s["group"][index], s["kind"][index]] = index
    rows = lookup[8 * (group // 16) + group % 8, kind]
    if np.any(rows < 128):
        raise ValueError("Unknown validator")
    bits = v["bits"][128:]
    h.eq(s["kind"][rows], kind)
    h.eq(v["language"][128:], group // 16)
    reply, keep = caller(s, rows, bits, a["choice"])
    second, other = caller(s, rows, bits, a["follow"][np.arange(256), reply])
    target = p.p.p.old.old.answers(bits, kind)
    rule = kind ^ 1
    h.eq(a["resolved"][np.arange(256), reply, second], rule)
    h.eq(target, h.table()[rule[:, None], a["states"]])
    h.eq(keep.sum(-1), 7)
    h.eq((keep & other).sum(-1), 6)
    h.eq(target[~keep], reply)
    h.eq(target[~other], second)
    return {
        "group": group,
        "reply": reply,
        "second": second,
        "keep": keep,
        "rule": rule,
        "target": target,
        "transport": s["transport"][rows],
        "lane": s["lane"][rows],
    }


def evaluate(a, z, j):
    current = a["actions"][j, np.arange(256), z["reply"]]
    hits = current == z["target"][..., None]
    success = (hits | ~z["keep"][..., None]).all(axis=1)
    return {"success": success, **main(success, z["group"], a["preserved"][j])}


def report():
    import rtm_repair_memostillbound_policy as bound
    import rtm_repair_memostillbudget_policy as budget
    import rtm_repair_memostillhint_policy as hint
    import rtm_repair_memostillprobe_policy as diagnosis
    import rtm_repair_memostillscale_policy as scale
    import rtm_repair_memostilltrust_policy as trust

    for n, path, digest in (
        (8353, h.DEST, LOCK),
        (8356, trust.DEST, "CHECK8356"),
        (8359, budget.DEST, "CHECK8359"),
        (8365, diagnosis.DEST, "CHECK8365"),
        (8368, scale.DEST, "CHECK8368"),
        (8371, bound.DEST, "CHECK8371"),
        (8374, hint.DEST, "CHECK8374"),
    ):
        if PINS[n] != digest:
            raise ValueError("Unfrozen reader")
        io.load(path, digest)
    s = io.load(p.p.p.old.old.DEST, PINS[8167])
    v = io.load(p.DEST, PINS[8350])
    a = io.load(h.DEST, LOCK)
    z = observe(s, v, a)
    return {
        "run": 8354,
        "registration": p.REG,
        "sources": [
            PINS[n] for n in (8167, 8350, 8353, 8356, 8359, 8365, 8368, 8371, 8374)
        ],
        "commit": COMMIT,
        "freeze": LOCK,
        "arms": h.NAMES,
        "layout": "Only the first reply is used for one-check scores. The conditional follow-up is archived for budget comparisons. All seven hidden actions must be correct.",
    }, {**z, **h.stack([evaluate(a, z, j) for j in range(2)])}


if __name__ == "__main__":
    io.save(DEST, *report())
